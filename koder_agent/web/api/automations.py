"""Automations: prompts this gateway sends on a schedule, each to a session of its own.

An automation says "run this prompt in this project on this schedule". When its
time comes the gateway starts a session worker in the project, the way creating
a session in the browser does, and submits the prompt. The run's session is
listed with every other session and is linked from the run's record.

Why this is not the terminal's ``/loop`` list
---------------------------------------------
``/loop`` jobs live in ``~/.koder/scheduled_tasks.json`` and hold a cron
expression and a prompt: no project, name or permission mode. Whichever
interactive session is open when a job's minute matches claims it and runs the
prompt inside its own conversation. Every session worker of this gateway runs
that claimer too, so an automation stored there would be picked up by a
terminal or web session as well and run a second time, in the wrong project.
Automations are therefore kept in ``~/.koder/web-automations.json``, which only
the gateway writes; the terminal's file is never touched. What the two share is
the cron dialect: expressions are validated and matched by the runtime's own
parser (``koder_agent/harness/cron/expression.py``) and read in local time, so
five fields mean the same thing in both places.

Rules the scheduler keeps
-------------------------
* Times are local to the machine the gateway runs on. Weekdays count from
  Sunday (0) to Saturday (6), as in cron.
* A run starts within ``LATE_LIMIT`` of its time or not at all. What came due
  while the gateway was stopped, or the machine asleep, is not replayed.
* One automation never has two runs in flight. While the session of its last
  run is still working or waiting for an answer, the next occurrence is skipped
  and "run now" is refused.
* A run is given the automation's own permission mode explicitly, so a
  permissive default in ``config.yaml`` or the environment cannot widen it.
* Occurrences are claimed under the store's lock: two gateways that share a
  home directory never start the same occurrence twice.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Awaitable, Callable, TypeVar

from aiohttp import web
from filelock import FileLock, Timeout

from ..http import (
    SUPERVISOR,
    ApiError,
    blocking,
    json_response,
    project_directory,
    read_json,
    text_field,
)
from ..supervisor import LiveSession, SessionError, SessionOptions, Supervisor

logger = logging.getLogger(__name__)

TICK_SECONDS = 20.0
LATE_LIMIT = timedelta(minutes=10)
RUN_HISTORY = 20
MAX_AUTOMATIONS = 50
NAME_LIMIT = 120
PROMPT_LIMIT = 8000
CRON_LIMIT = 200
MAX_INTERVAL_MINUTES = 366 * 24 * 60
# Far enough to reach a 29 February from any day.
SEARCH_DAYS = 8 * 366
PREVIEW_RUNS = 3

_TIME_OF_DAY = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")
_IN_FLIGHT = {"starting", "running", "needs_input"}
_EVERY_DAY = frozenset(range(1, 32))
_EVERY_MONTH = frozenset(range(1, 13))
_EVERY_WEEKDAY = frozenset(range(7))

_T = TypeVar("_T")
Automation = dict[str, Any]


class ScheduleError(ValueError):
    """A schedule the scheduler cannot keep; the message is shown to the user."""


class StoreError(RuntimeError):
    """The automations file cannot be used as it is; the message says why."""


# -- time ------------------------------------------------------------------------


class Clock:
    """The present moment and the zone wall-clock times are read in.

    ``zone`` is ``None`` for the machine's own zone, with its daylight-saving
    rules. Tests fix both the zone and the moment.
    """

    def __init__(self, zone: tzinfo | None = None) -> None:
        self.zone = zone

    def now(self) -> datetime:
        return self.local(datetime.now().astimezone())

    def local(self, moment: datetime) -> datetime:
        """``moment`` as this zone's clocks read it then, with the offset they have then."""
        return moment.astimezone(timezone.utc).astimezone(self.zone)

    def wall(self, moment: datetime) -> datetime:
        """``moment`` as a naive wall-clock reading in this zone."""
        return self.local(moment).replace(tzinfo=None)

    def moment(self, wall: datetime) -> datetime:
        """The moment a naive wall-clock reading names in this zone."""
        return wall.replace(tzinfo=self.zone) if self.zone else wall.astimezone()

    def stamp(self, moment: datetime) -> str:
        """``moment`` as stored and sent: ISO 8601 with this zone's offset."""
        return self.local(moment).isoformat(timespec="seconds")


def _moment(stamp: Any) -> datetime | None:
    """A stored stamp as a moment; ``None`` when it is absent or not one."""
    if not isinstance(stamp, str):
        return None
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


def _offset_label(moment: datetime) -> str:
    """The zone of ``moment`` as people write it, for example ``UTC+08:00``."""
    minutes = int((moment.utcoffset() or timedelta()).total_seconds() // 60)
    sign = "-" if minutes < 0 else "+"
    return f"UTC{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


# -- schedules -------------------------------------------------------------------


def parse_schedule(value: Any) -> dict[str, Any]:
    """``value`` as a schedule in its stored form; anything else is refused."""
    if not isinstance(value, dict):
        raise ScheduleError("`schedule` must be an object with a `kind`.")
    kind = value.get("kind")
    if kind == "interval":
        return _parse_interval(value)
    if kind == "daily":
        return _parse_daily(value)
    if kind == "cron":
        return _parse_cron(value)
    raise ScheduleError("`schedule.kind` must be interval, daily or cron.")


def _parse_interval(value: dict[str, Any]) -> dict[str, Any]:
    minutes = value.get("minutes")
    if type(minutes) is not int or minutes < 1:
        raise ScheduleError("An interval is a whole number of minutes, at least 1.")
    if minutes > MAX_INTERVAL_MINUTES:
        raise ScheduleError("An interval is at most one year.")
    return {"kind": "interval", "minutes": minutes}


def _parse_daily(value: dict[str, Any]) -> dict[str, Any]:
    at = value.get("time")
    if not isinstance(at, str) or not _TIME_OF_DAY.fullmatch(at):
        raise ScheduleError("A daily time is written HH:MM, from 00:00 to 23:59.")
    schedule: dict[str, Any] = {"kind": "daily", "time": at}
    weekdays = value.get("weekdays")
    if weekdays is None:
        return schedule
    if not isinstance(weekdays, list) or any(
        type(day) is not int or not 0 <= day <= 6 for day in weekdays
    ):
        raise ScheduleError("`weekdays` lists days from 0 (Sunday) to 6 (Saturday).")
    chosen = sorted(set(weekdays))
    if 0 < len(chosen) < 7:
        schedule["weekdays"] = chosen
    return schedule


def _parse_cron(value: dict[str, Any]) -> dict[str, Any]:
    from koder_agent.harness.cron.expression import validate_cron

    expression = value.get("expression")
    if not isinstance(expression, str) or not expression.strip():
        raise ScheduleError("A cron schedule needs an expression of five fields.")
    expression = " ".join(expression.split())
    if len(expression) > CRON_LIMIT:
        raise ScheduleError("The cron expression is too long.")
    problem = validate_cron(expression)
    if problem:
        raise ScheduleError(f"Invalid cron expression: {problem}")
    return {"kind": "cron", "expression": expression}


@dataclass(frozen=True)
class _WallTimes:
    """The local days and times of day a schedule names."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]


@functools.lru_cache(maxsize=128)
def _cron_times(expression: str) -> _WallTimes:
    """What a valid expression matches, decided field by field by the runtime's matcher."""
    from koder_agent.harness.cron.expression import field_matches

    def matching(field: str, low: int, high: int, top: int | None = None) -> tuple[int, ...]:
        return tuple(
            value
            for value in range(low, high + 1)
            if field_matches(field, value, low, high if top is None else top)
        )

    minute, hour, day, month, weekday = expression.split()
    return _WallTimes(
        minutes=matching(minute, 0, 59),
        hours=matching(hour, 0, 23),
        days=frozenset(matching(day, 1, 31)),
        months=frozenset(matching(month, 1, 12)),
        # The field also accepts 7 for Sunday; the matcher folds it onto 0.
        weekdays=frozenset(matching(weekday, 0, 6, 7)),
    )


def _daily_times(schedule: dict[str, Any]) -> _WallTimes:
    hour, minute = (int(part) for part in schedule["time"].split(":"))
    weekdays = frozenset(schedule.get("weekdays") or _EVERY_WEEKDAY)
    return _WallTimes((minute,), (hour,), _EVERY_DAY, _EVERY_MONTH, weekdays)


def _next_wall_time(times: _WallTimes, after: datetime, clock: Clock) -> datetime | None:
    """The first of ``times`` later than ``after``, or ``None`` if none is in reach."""
    first = clock.wall(after).date()
    for offset in range(SEARCH_DAYS):
        day = first + timedelta(days=offset)
        # As the runtime's ``cron_matches_now``: every field has to match.
        if (
            day.month not in times.months
            or day.day not in times.days
            or (day.weekday() + 1) % 7 not in times.weekdays
        ):
            continue
        for hour in times.hours:
            for minute in times.minutes:
                due = clock.moment(datetime.combine(day, time(hour, minute)))
                if due > after:
                    return clock.local(due)
    return None


def _next_interval(step: timedelta, after: datetime, anchor: datetime | None) -> datetime:
    if anchor is None:
        return after + step
    if anchor > after:
        return anchor
    return anchor + ((after - anchor) // step + 1) * step


def next_run(
    schedule: dict[str, Any], after: datetime, clock: Clock, *, anchor: datetime | None = None
) -> datetime | None:
    """The first moment later than ``after`` at which ``schedule`` comes due.

    An interval counts on from ``anchor``, its previous due time, when there is
    one, so an occurrence that was skipped does not shift those that follow.
    ``None`` means the schedule never comes due (a cron date that does not exist).
    """
    if schedule["kind"] == "interval":
        step = timedelta(minutes=schedule["minutes"])
        return clock.local(_next_interval(step, after, anchor))
    if schedule["kind"] == "daily":
        return _next_wall_time(_daily_times(schedule), after, clock)
    return _next_wall_time(_cron_times(schedule["expression"]), after, clock)


def upcoming(schedule: dict[str, Any], after: datetime, clock: Clock, count: int) -> list[datetime]:
    """The next ``count`` moments ``schedule`` comes due after ``after``."""
    runs: list[datetime] = []
    moment: datetime | None = after
    while moment is not None and len(runs) < count:
        moment = next_run(schedule, moment, clock)
        if moment is not None:
            runs.append(moment)
    return runs


# -- storage ---------------------------------------------------------------------


def _usable(item: Any) -> bool:
    """Whether a stored entry has what a run needs; a hand edit may not."""
    if not isinstance(item, dict):
        return False
    if not all(isinstance(item.get(key), str) and item[key] for key in ("id", "prompt", "cwd")):
        return False
    try:
        parse_schedule(item.get("schedule"))
    except ScheduleError:
        return False
    return True


def _find(items: list[Any], automation_id: str) -> Automation:
    for item in items:
        if _usable(item) and item["id"] == automation_id:
            return item
    raise ApiError(404, "No such automation.")


class AutomationStore:
    """``~/.koder/web-automations.json``: read freely, changed under a lock.

    A read takes no lock and creates nothing, because the file is only ever
    replaced whole. Keys and entries the gateway does not understand are kept
    as they were written.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path or Path.home() / ".koder" / "web-automations.json"

    def _document(self) -> dict[str, Any]:
        path = self.path
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"version": 1, "automations": []}
        except (OSError, UnicodeDecodeError) as error:
            raise StoreError(f"Could not read {path}: {error}") from error
        try:
            document = json.loads(text) if text.strip() else {}
        except ValueError as error:
            raise StoreError(f"{path} is not valid JSON. Repair or remove it.") from error
        if not isinstance(document, dict) or not isinstance(
            document.setdefault("automations", []), list
        ):
            raise StoreError(f"{path} does not hold a list of automations. Repair or remove it.")
        return document

    def read(self) -> list[Automation]:
        """Every automation the gateway can run, as stored."""
        return [item for item in self._document()["automations"] if _usable(item)]

    def change(self, edit: Callable[[list[Any]], _T]) -> _T:
        """Apply ``edit`` to the stored list and publish the result atomically."""
        from koder_agent.utils.atomic_file import write_text_atomic

        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(path) + ".lock", timeout=5):
                document = self._document()
                before = copy.deepcopy(document)
                result = edit(document["automations"])
                if document != before:
                    document.setdefault("version", 1)
                    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
                    write_text_atomic(path, text)
                return result
        except Timeout as error:
            raise StoreError(
                "The automations file is in use by another process. Try again."
            ) from error


def _new_id(items: list[Any]) -> str:
    """A short id no stored entry has."""
    taken = {item.get("id") for item in items if isinstance(item, dict)}
    while True:
        candidate = uuid.uuid4().hex[:8]
        if candidate not in taken:
            return candidate


def _record_run(automation_id: str, record: dict[str, Any], items: list[Any]) -> None:
    """Keep ``record`` as the newest run; an automation deleted meanwhile keeps none."""
    for item in items:
        if _usable(item) and item["id"] == automation_id:
            runs = [run for run in item.get("runs") or [] if isinstance(run, dict)]
            item["runs"] = [*runs, record][-RUN_HISTORY:]


# -- the service -----------------------------------------------------------------


def _permission_mode(value: Any) -> str:
    """A permission mode by its runtime name; nothing chosen means ``default``."""
    from koder_agent.harness.permissions.modes import PermissionMode

    try:
        return PermissionMode(str(value or PermissionMode.DEFAULT.value)).value
    except ValueError:
        allowed = ", ".join(mode.value for mode in PermissionMode)
        raise ApiError(400, f"`permission_mode` must be one of: {allowed}.") from None


def _stored_mode(item: Automation) -> str:
    """The mode a stored automation runs in; an unreadable one falls back to asking."""
    try:
        return _permission_mode(item.get("permission_mode"))
    except ApiError:
        return "default"


class Automations:
    """The gateway's automations: their store, their clock and the runs in flight."""

    def __init__(
        self,
        supervisor: Supervisor,
        *,
        store: AutomationStore | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.supervisor = supervisor
        self.store = store or AutomationStore()
        self.clock = clock or Clock()
        self._starting: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._timer: asyncio.Task[None] | None = None
        self._store_problem = ""

    # -- reading -----------------------------------------------------------------

    async def describe(self) -> dict[str, Any]:
        now = self.clock.now()
        items = await blocking(self.store.read)
        return {
            "automations": [self.public(item) for item in items],
            "now": self.clock.stamp(now),
            "timezone": _offset_label(now),
            "home": str(Path.home()),
            "limit": MAX_AUTOMATIONS,
        }

    async def get(self, automation_id: str) -> Automation:
        return _find(await blocking(self.store.read), automation_id)

    def public(self, item: Automation) -> dict[str, Any]:
        """A stored automation as the client sees it, newest run first."""
        runs = [run for run in item.get("runs") or [] if isinstance(run, dict)][-RUN_HISTORY:]
        runs.reverse()
        enabled = item.get("enabled") is True
        return {
            "id": item["id"],
            "name": str(item.get("name") or ""),
            "prompt": item["prompt"],
            "cwd": item["cwd"],
            "schedule": parse_schedule(item["schedule"]),
            "enabled": enabled,
            "permission_mode": _stored_mode(item),
            "created_at": item.get("created_at"),
            "next_run": item.get("next_run") if enabled else None,
            "last_run": runs[0] if runs else None,
            "runs": runs,
            "activity": self._activity(item),
        }

    def preview(self, schedule: dict[str, Any]) -> dict[str, Any]:
        now = self.clock.now()
        runs = upcoming(schedule, now, self.clock, PREVIEW_RUNS)
        if not runs:
            raise ScheduleError("This schedule never comes due.")
        return {
            "runs": [self.clock.stamp(run) for run in runs],
            "timezone": _offset_label(now),
        }

    # -- editing -----------------------------------------------------------------

    def _scheduled(
        self, schedule: dict[str, Any], now: datetime, *, anchor: datetime | None = None
    ) -> str | None:
        due = next_run(schedule, now, self.clock, anchor=anchor)
        return self.clock.stamp(due) if due is not None else None

    async def create(self, fields: dict[str, Any]) -> dict[str, Any]:
        now = self.clock.now()
        automation: Automation = {
            "id": "",
            **fields,
            "created_at": self.clock.stamp(now),
            "next_run": self._scheduled(fields["schedule"], now) if fields["enabled"] else None,
            "runs": [],
        }

        def add(items: list[Any]) -> None:
            if len(items) >= MAX_AUTOMATIONS:
                raise ApiError(
                    409, f"There are already {MAX_AUTOMATIONS} automations. Delete one first."
                )
            automation["id"] = _new_id(items)
            items.append(automation)

        await blocking(self.store.change, add)
        return self.public(automation)

    async def update(self, automation_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        await self.get(automation_id)  # An unknown id is refused before anything is written.
        now = self.clock.now()

        def edit(items: list[Any]) -> Automation:
            item = _find(items, automation_id)
            schedule = parse_schedule(item["schedule"])
            was_enabled = item.get("enabled") is True
            item.update(fields)
            if item.get("enabled") is not True:
                item["next_run"] = None
            elif not was_enabled or item["schedule"] != schedule or not item.get("next_run"):
                item["next_run"] = self._scheduled(item["schedule"], now)
            return copy.deepcopy(item)

        return self.public(await blocking(self.store.change, edit))

    async def delete(self, automation_id: str) -> None:
        await self.get(automation_id)

        def remove(items: list[Any]) -> None:
            items.remove(_find(items, automation_id))

        await blocking(self.store.change, remove)

    # -- running -----------------------------------------------------------------

    def _last_session(self, item: Automation) -> LiveSession | None:
        runs = [run for run in item.get("runs") or [] if isinstance(run, dict)]
        session_id = runs[-1].get("session_id") if runs else None
        return self.supervisor.live(session_id) if isinstance(session_id, str) else None

    def _activity(self, item: Automation) -> str | None:
        """What a run of this automation is doing now, if one is in flight."""
        if item["id"] in self._starting:
            return "starting"
        session = self._last_session(item)
        return session.state if session is not None and session.state in _IN_FLIGHT else None

    async def run_now(self, automation_id: str) -> dict[str, Any]:
        """Start a run at once and return its record."""
        item = await self.get(automation_id)
        if self._activity(item) is not None:
            raise ApiError(409, "This automation is already running.")
        # The run finishes even if the browser that asked for it goes away.
        return await asyncio.shield(self._launch(item, "manual"))

    def _launch(self, item: Automation, trigger: str) -> asyncio.Task[dict[str, Any]]:
        key = item["id"]
        task = asyncio.create_task(self._run(item, trigger), name=f"koder-web-automation-{key}")
        self._starting[key] = task

        def settle(done: asyncio.Task[dict[str, Any]]) -> None:
            if self._starting.get(key) is done:
                del self._starting[key]
            if not done.cancelled() and done.exception() is not None:
                logger.error(
                    "Automation %s could not record its run", key, exc_info=done.exception()
                )

        task.add_done_callback(settle)
        return task

    async def _run(self, item: Automation, trigger: str) -> dict[str, Any]:
        """Start one run and keep its record; a start that fails is a record, not an error."""
        record: dict[str, Any] = {
            "at": self.clock.stamp(self.clock.now()),
            "trigger": trigger,
            "session_id": None,
            "outcome": "failed",
        }
        try:
            record["session_id"] = await self._open_session(item)
            record["outcome"] = "started"
        except (SessionError, OSError, ValueError) as error:
            record["error"] = str(error) or type(error).__name__
        except Exception as error:  # noqa: BLE001 - one automation must not stop the others
            logger.exception("Automation %s failed to start", item["id"])
            record["error"] = f"{type(error).__name__}: {error}"
        await blocking(self.store.change, functools.partial(_record_run, item["id"], record))
        return record

    async def _session_options(self, item: Automation) -> SessionOptions:
        """What creating a session in the browser would pass for this run."""
        from koder_agent.harness.permissions.modes import PermissionMode

        if not await blocking(Path(item["cwd"]).is_dir):
            raise SessionError(f"The project directory is unavailable: {item['cwd']}")
        options = SessionOptions(cwd=item["cwd"], name=str(item.get("name") or "") or None)
        # Always explicit: the configured default must not decide for an unattended run.
        options.env["KODER_PERMISSION_MODE"] = PermissionMode(_stored_mode(item)).value
        return options

    async def _reserve(self, options: SessionOptions) -> str:
        """A fresh session id, held as a draft the way a new session in the browser is."""
        from koder_agent.utils.sessions import default_session_local_ms

        while True:
            session_id = default_session_local_ms()
            if (
                session_id not in self.supervisor.drafts
                and session_id not in self.supervisor.sessions
            ):
                self.supervisor.draft(session_id, options)
                return session_id
            # Ids are millisecond timestamps: two runs of one tick wait for the next one.
            await asyncio.sleep(0.001)

    async def _open_session(self, item: Automation) -> str:
        """Start a worker for the run, hand it the prompt and return its session id."""
        options = await self._session_options(item)
        session_id = await self._reserve(options)
        try:
            session = await self.supervisor.ensure(session_id, options)
            session.send({"type": "submit", "text": item["prompt"], "images": []})
            await session.wait_ready()
        except BaseException as error:
            self.supervisor.drafts.pop(session_id, None)
            if isinstance(error, Exception):
                # A worker that never became ready must not run the prompt later.
                await self.supervisor.stop(session_id)
            raise
        return session_id

    # -- the scheduler -----------------------------------------------------------

    def _due(self, item: Automation, now: datetime) -> bool:
        if item.get("enabled") is not True:
            return False
        scheduled = _moment(item.get("next_run"))
        return scheduled is None or scheduled <= now

    def _claim(self, now: datetime, items: list[Any]) -> list[Automation]:
        """Move every due automation on to its next time; return those to start now."""
        claimed: list[Automation] = []
        for item in items:
            if not _usable(item) or not self._due(item, now):
                continue
            scheduled = _moment(item.get("next_run"))
            item["next_run"] = self._scheduled(
                parse_schedule(item["schedule"]), now, anchor=scheduled
            )
            if scheduled is not None and now - scheduled <= LATE_LIMIT:
                claimed.append(copy.deepcopy(item))
        return claimed

    async def tick(self) -> list[asyncio.Task[dict[str, Any]]]:
        """Start what is due now; the starts set in motion are returned."""
        now = self.clock.now()
        if not any(self._due(item, now) for item in await blocking(self.store.read)):
            return []
        claimed = await blocking(self.store.change, functools.partial(self._claim, now))
        starts = []
        for item in claimed:
            if self._activity(item) is not None:
                logger.info(
                    "Automation %s is still running; this occurrence is skipped", item["id"]
                )
                continue
            starts.append(self._launch(item, "schedule"))
        return starts

    async def _keep_time(self) -> None:
        while True:
            try:
                await self.tick()
                self._store_problem = ""
            except StoreError as error:
                if str(error) != self._store_problem:
                    self._store_problem = str(error)
                    logger.warning("Automations are paused: %s", error)
            except Exception:  # noqa: BLE001 - the next tick tries again
                logger.exception("The automation scheduler failed a tick")
            await asyncio.sleep(TICK_SECONDS)

    @property
    def running(self) -> bool:
        """Whether the schedule is being checked."""
        return self._timer is not None and not self._timer.done()

    def start(self) -> None:
        """Begin checking the schedule; needs a running event loop."""
        if self._timer is None:
            self._timer = asyncio.create_task(self._keep_time(), name="koder-web-automations")

    async def close(self) -> None:
        """Stop the scheduler and abandon starts that have not finished."""
        tasks = [task for task in (self._timer, *self._starting.values()) if task is not None]
        self._timer = None
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


AUTOMATIONS: web.AppKey[Automations] = web.AppKey("automations", Automations)


# -- requests --------------------------------------------------------------------

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


def _reported(handler: Handler) -> Handler:
    """Turn what the store or a schedule refuses into the response that says so."""

    @functools.wraps(handler)
    async def wrapped(request: web.Request) -> web.StreamResponse:
        try:
            return await handler(request)
        except ScheduleError as error:
            raise ApiError(400, str(error)) from error
        except StoreError as error:
            raise ApiError(409, str(error)) from error

    return wrapped


def _title(prompt: str) -> str:
    """A name for an automation that was given none: the start of its prompt."""
    line = " ".join(prompt.split())
    return line if len(line) <= 60 else line[:59].rstrip() + "…"


def _schedule_field(service: Automations, value: Any) -> dict[str, Any]:
    schedule = parse_schedule(value)
    if next_run(schedule, service.clock.now(), service.clock) is None:
        raise ScheduleError("This schedule never comes due.")
    return schedule


def _fields(request: web.Request, body: dict[str, Any], *, creating: bool) -> dict[str, Any]:
    """The fields of ``body`` in their stored form; when creating, with their defaults."""
    service = request.app[AUTOMATIONS]
    fields: dict[str, Any] = {}
    if creating or "prompt" in body:
        fields["prompt"] = text_field(body, "prompt", limit=PROMPT_LIMIT).strip()
        if not fields["prompt"]:
            raise ApiError(400, "`prompt` is required.")
    if creating or "name" in body:
        name = text_field(body, "name", required=not creating, limit=NAME_LIMIT).strip()
        if not name and not creating:
            raise ApiError(400, "`name` is required.")
        fields["name"] = name or _title(fields["prompt"])
    if creating or "cwd" in body:
        fields["cwd"] = project_directory(request, body.get("cwd"))
    if creating or "schedule" in body:
        fields["schedule"] = _schedule_field(service, body.get("schedule"))
    if creating or "enabled" in body:
        enabled = body.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ApiError(400, "`enabled` must be true or false.")
        fields["enabled"] = enabled
    if creating or "permission_mode" in body:
        fields["permission_mode"] = _permission_mode(body.get("permission_mode"))
    return fields


@_reported
async def list_automations(request: web.Request) -> web.Response:
    return json_response(await request.app[AUTOMATIONS].describe())


@_reported
async def create_automation(request: web.Request) -> web.Response:
    fields = _fields(request, await read_json(request), creating=True)
    automation = await request.app[AUTOMATIONS].create(fields)
    return json_response({"automation": automation}, status=201)


@_reported
async def update_automation(request: web.Request) -> web.Response:
    fields = _fields(request, await read_json(request), creating=False)
    if not fields:
        raise ApiError(400, "Nothing to change.")
    automation = await request.app[AUTOMATIONS].update(request.match_info["id"], fields)
    return json_response({"automation": automation})


@_reported
async def delete_automation(request: web.Request) -> web.Response:
    await request.app[AUTOMATIONS].delete(request.match_info["id"])
    return json_response({"ok": True})


@_reported
async def run_automation(request: web.Request) -> web.Response:
    service = request.app[AUTOMATIONS]
    run = await service.run_now(request.match_info["id"])
    automation = service.public(await service.get(request.match_info["id"]))
    return json_response({"automation": automation, "run": run})


@_reported
async def preview_schedule(request: web.Request) -> web.Response:
    body = await read_json(request)
    service = request.app[AUTOMATIONS]
    return json_response(service.preview(parse_schedule(body.get("schedule"))))


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/automations", list_automations)
    routes.add_post("/api/automations", create_automation)
    routes.add_post("/api/automations/preview", preview_schedule)
    routes.add_patch("/api/automations/{id}", update_automation)
    routes.add_delete("/api/automations/{id}", delete_automation)
    routes.add_post("/api/automations/{id}/run", run_automation)


def setup(app: web.Application) -> None:
    """Keep the automations on the application and their schedule while it serves."""
    service = Automations(app[SUPERVISOR])
    app[AUTOMATIONS] = service

    async def start(_app: web.Application) -> None:
        service.start()

    async def stop(_app: web.Application) -> None:
        await service.close()

    app.on_startup.append(start)
    app.on_cleanup.append(stop)
