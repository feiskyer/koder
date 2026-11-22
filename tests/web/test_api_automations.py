"""``/api/automations``: prompts the gateway starts on a schedule, each in its own session."""

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from koder_agent.web.api import automations
from koder_agent.web.http import SUPERVISOR
from koder_agent.web.supervisor import SessionError

ZONE = timezone(timedelta(hours=8))
# A Monday morning.
START = datetime(2026, 3, 2, 9, 0, tzinfo=ZONE)
HOURLY = {"kind": "interval", "minutes": 60}


class FixedClock(automations.Clock):
    """A clock that stands still until a test moves it."""

    def __init__(self, moment):
        super().__init__(moment.tzinfo)
        self.at = moment

    def now(self):
        return self.at

    def advance(self, **delta):
        self.at += timedelta(**delta)


class FakeSession:
    """What a run needs from a live session, recorded instead of performed."""

    def __init__(self, session_id, options):
        self.session_id = session_id
        self.options = options
        self.sent = []
        self.state = "running"
        self.closed = False
        self.announced = None

    def send(self, message):
        self.sent.append(message)

    async def wait_ready(self):
        return None

    async def stop(self):
        self.closed = True

    def summary(self):
        return {"id": self.session_id, "live": not self.closed, "state": self.state}


class RecordingSupervisor:
    """Stands in for ``Supervisor.ensure``: no worker process is started."""

    def __init__(self, supervisor):
        self.supervisor = supervisor
        self.sessions = []
        self.failure = None
        self.not_ready = None

    async def ensure(self, session_id, options):
        if self.failure is not None:
            raise self.failure
        session = FakeSession(session_id, options)
        if self.not_ready is not None:

            async def never_ready():
                raise self.not_ready

            session.wait_ready = never_ready
        self.sessions.append(session)
        self.supervisor.sessions[session_id] = session
        self.supervisor.drafts.pop(session_id, None)
        return session


@pytest.fixture
def service(api):
    """The gateway's automations at a fixed moment, starting sessions that are fakes."""
    found = api.app[automations.AUTOMATIONS]
    found.clock = FixedClock(START)
    supervisor = api.app[SUPERVISOR]
    found.recorder = RecordingSupervisor(supervisor)
    supervisor.ensure = found.recorder.ensure
    return found


def _stamp(moment):
    return moment.isoformat(timespec="seconds")


def _stored(client):
    return json.loads((client.home / ".koder" / "web-automations.json").read_text())


async def _create(client, **fields):
    body = {"prompt": "Check the build", "schedule": HOURLY, **fields}
    response = await client.post("/api/automations", json=body)
    payload = await response.json()
    assert response.status == 201, payload
    return payload["automation"]


async def _listed(client):
    payload = await (await client.get("/api/automations")).json()
    return payload["automations"]


async def _tick(service):
    """One scheduler pass, waited for until its starts have settled."""
    starts = await service.tick()
    await asyncio.gather(*starts)
    return len(starts)


# -- listing and creating ---------------------------------------------------------


@pytest.mark.asyncio
async def test_the_list_starts_empty_and_reading_it_creates_nothing(api, service):
    payload = await (await api.get("/api/automations")).json()

    assert payload["automations"] == []
    assert payload["now"] == _stamp(START) and payload["timezone"] == "UTC+08:00"
    assert payload["limit"] == automations.MAX_AUTOMATIONS and payload["home"] == str(api.home)
    assert await service.tick() == []
    assert not (api.home / ".koder").exists()


@pytest.mark.asyncio
async def test_create_fills_defaults_and_stores_the_automation(api, service):
    created = await _create(api, prompt="  Summarise yesterday's commits.\nKeep it short.  ")

    assert created == {
        "id": created["id"],
        "name": "Summarise yesterday's commits. Keep it short.",
        "prompt": "Summarise yesterday's commits.\nKeep it short.",
        "cwd": str(api.project.resolve()),
        "schedule": HOURLY,
        "enabled": True,
        "permission_mode": "default",
        "created_at": _stamp(START),
        "next_run": _stamp(START + timedelta(hours=1)),
        "last_run": None,
        "runs": [],
        "activity": None,
    }
    assert len(created["id"]) == 8
    assert await _listed(api) == [created]
    stored = _stored(api)
    assert stored["version"] == 1 and stored["automations"][0]["id"] == created["id"]


@pytest.mark.asyncio
async def test_create_takes_every_field_the_client_sends(api, service, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    created = await _create(
        api,
        name="Nightly review",
        cwd=str(elsewhere),
        schedule={"kind": "daily", "time": "22:15", "weekdays": [5, 1, 1]},
        enabled=False,
        permission_mode="bypass",
    )

    assert created["name"] == "Nightly review" and created["cwd"] == str(elsewhere.resolve())
    assert created["schedule"] == {"kind": "daily", "time": "22:15", "weekdays": [1, 5]}
    assert created["enabled"] is False and created["next_run"] is None
    assert created["permission_mode"] == "bypass"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change, reason",
    [
        ({"prompt": None}, "`prompt` is required"),
        ({"prompt": "   \n "}, "`prompt` is required"),
        ({"prompt": "x" * 8001}, "`prompt` is too long"),
        ({"prompt": 7}, "`prompt` must be a string"),
        ({"name": "n" * 121}, "`name` is too long"),
        ({"cwd": "relative/path"}, "absolute path"),
        ({"cwd": "/no/such/directory/anywhere"}, "Not a directory"),
        ({"schedule": None}, "`schedule` must be an object"),
        ({"schedule": {"kind": "weekly"}}, "interval, daily or cron"),
        ({"schedule": {"kind": "interval", "minutes": 0}}, "at least 1"),
        ({"schedule": {"kind": "interval", "minutes": 1.5}}, "whole number"),
        ({"schedule": {"kind": "interval", "minutes": "5"}}, "whole number"),
        ({"schedule": {"kind": "interval", "minutes": True}}, "whole number"),
        ({"schedule": {"kind": "interval", "minutes": 10**7}}, "at most one year"),
        ({"schedule": {"kind": "daily", "time": "24:00"}}, "HH:MM"),
        ({"schedule": {"kind": "daily", "time": "9:00"}}, "HH:MM"),
        ({"schedule": {"kind": "daily", "time": "09:00", "weekdays": [7]}}, "0 (Sunday)"),
        ({"schedule": {"kind": "daily", "time": "09:00", "weekdays": "mon"}}, "0 (Sunday)"),
        ({"schedule": {"kind": "cron", "expression": ""}}, "five fields"),
        ({"schedule": {"kind": "cron", "expression": "0 9 * *"}}, "Expected 5 fields"),
        ({"schedule": {"kind": "cron", "expression": "61 * * * *"}}, "Invalid cron field 1"),
        ({"schedule": {"kind": "cron", "expression": "0 0 31 2 *"}}, "never comes due"),
        ({"enabled": "yes"}, "`enabled` must be true or false"),
        ({"permission_mode": "root"}, "`permission_mode` must be one of"),
    ],
)
async def test_create_refuses_what_it_cannot_run_and_writes_nothing(api, service, change, reason):
    body = {"prompt": "Check the build", "schedule": HOURLY, **change}

    response = await api.post("/api/automations", json=body)

    assert response.status == 400
    assert reason in (await response.json())["error"]
    assert not (api.home / ".koder").exists()


@pytest.mark.asyncio
async def test_an_interval_of_one_minute_and_a_prompt_of_8000_characters_are_accepted(api, service):
    created = await _create(api, prompt="p" * 8000, schedule={"kind": "interval", "minutes": 1})

    assert created["next_run"] == _stamp(START + timedelta(minutes=1))
    assert len(created["prompt"]) == 8000 and created["name"].endswith("…")


@pytest.mark.asyncio
async def test_no_more_automations_are_taken_than_the_limit(api, service, monkeypatch):
    monkeypatch.setattr(automations, "MAX_AUTOMATIONS", 2)
    await _create(api)
    await _create(api)

    refused = await api.post("/api/automations", json={"prompt": "One more", "schedule": HOURLY})

    assert refused.status == 409 and "Delete one first" in (await refused.json())["error"]
    assert len(await _listed(api)) == 2


# -- next run ---------------------------------------------------------------------


async def _preview(client, schedule):
    response = await client.post("/api/automations/preview", json={"schedule": schedule})
    payload = await response.json()
    assert response.status == 200, payload
    assert payload["timezone"] == "UTC+08:00"
    return payload["runs"]


def _at(day, hour, minute=0):
    return _stamp(datetime(2026, 3, day, hour, minute, tzinfo=ZONE))


@pytest.mark.asyncio
async def test_an_interval_counts_from_now(api, service):
    assert await _preview(api, {"kind": "interval", "minutes": 90}) == [
        _at(2, 10, 30),
        _at(2, 12),
        _at(2, 13, 30),
    ]


@pytest.mark.asyncio
async def test_a_daily_time_comes_due_today_only_when_it_is_still_ahead(api, service):
    assert await _preview(api, {"kind": "daily", "time": "18:30"}) == [
        _at(2, 18, 30),
        _at(3, 18, 30),
        _at(4, 18, 30),
    ]
    # 09:00 is this very minute: the next occurrence is tomorrow's.
    assert (await _preview(api, {"kind": "daily", "time": "09:00"}))[0] == _at(3, 9)
    assert (await _preview(api, {"kind": "daily", "time": "08:59"}))[0] == _at(3, 8, 59)


@pytest.mark.asyncio
async def test_daily_weekdays_count_from_sunday_as_cron_does(api, service):
    weekend = {"kind": "daily", "time": "07:45", "weekdays": [6, 0]}

    assert await _preview(api, weekend) == [_at(7, 7, 45), _at(8, 7, 45), _at(14, 7, 45)]
    # Monday itself, later today.
    monday = {"kind": "daily", "time": "12:00", "weekdays": [1]}
    assert await _preview(api, monday) == [_at(2, 12), _at(9, 12), _at(16, 12)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expression, expected",
    [
        ("*/15 9-10 * * 1-5", [_at(2, 9, 15), _at(2, 9, 30), _at(2, 9, 45)]),
        ("0 9 * * *", [_at(3, 9), _at(4, 9), _at(5, 9)]),
        ("30 8 * * 7", [_at(8, 8, 30), _at(15, 8, 30), _at(22, 8, 30)]),
        ("0 6 15 * *", [_at(15, 6), "2026-04-15T06:00:00+08:00", "2026-05-15T06:00:00+08:00"]),
        (
            "0 0 29 2 *",
            ["2028-02-29T00:00:00+08:00", "2032-02-29T00:00:00+08:00", "2036-02-29T00:00:00+08:00"],
        ),
        # Day of month and day of week must both match, as in the runtime's matcher.
        ("0 12 13 * 5", [_at(13, 12), "2026-11-13T12:00:00+08:00", "2027-08-13T12:00:00+08:00"]),
    ],
)
async def test_cron_times_are_the_ones_the_runtime_parser_matches(
    api, service, expression, expected
):
    from koder_agent.harness.cron.expression import cron_matches_now

    runs = await _preview(api, {"kind": "cron", "expression": f"  {expression}  "})

    assert runs == expected
    for run in runs:
        assert cron_matches_now(expression, datetime.fromisoformat(run).replace(tzinfo=None))


@pytest.mark.asyncio
async def test_preview_refuses_a_schedule_it_cannot_keep(api, service):
    for schedule in ({"kind": "cron", "expression": "0 0 30 2 *"}, {"kind": "daily"}, "hourly"):
        response = await api.post("/api/automations/preview", json={"schedule": schedule})
        assert response.status == 400 and (await response.json())["error"]


def test_a_wall_clock_time_skipped_by_daylight_saving_runs_when_the_clocks_resume():
    zoneinfo = pytest.importorskip("zoneinfo")
    try:
        new_york = zoneinfo.ZoneInfo("America/New_York")
    except zoneinfo.ZoneInfoNotFoundError:
        pytest.skip("this machine has no time zone database")
    clock = automations.Clock(new_york)
    # Clocks jump from 02:00 to 03:00 on 8 March 2026.
    before = datetime(2026, 3, 7, 12, 0, tzinfo=new_york)

    due = automations.next_run({"kind": "daily", "time": "02:30"}, before, clock)
    hourly = automations.upcoming({"kind": "interval", "minutes": 60}, due, clock, 2)

    assert clock.stamp(due) == "2026-03-08T03:30:00-04:00"
    assert [clock.stamp(run) for run in hourly] == [
        "2026-03-08T04:30:00-04:00",
        "2026-03-08T05:30:00-04:00",
    ]
    following = automations.next_run({"kind": "daily", "time": "02:30"}, due, clock)
    assert clock.stamp(following) == "2026-03-09T02:30:00-04:00"


def test_the_machine_clock_reads_local_time_with_its_offset():
    clock = automations.Clock()

    now = clock.now()

    assert now.utcoffset() == datetime.now().astimezone().utcoffset()
    assert clock.moment(clock.wall(now)) == now
    assert automations._moment(clock.stamp(now)) == now.replace(microsecond=0)


# -- editing ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_patch_changes_fields_and_reschedules_only_when_the_schedule_does(api, service):
    created = await _create(api)
    path = f"/api/automations/{created['id']}"
    service.clock.advance(minutes=20)

    renamed = (await (await api.patch(path, json={"name": "Build watch"})).json())["automation"]
    moved = (
        await (await api.patch(path, json={"schedule": {"kind": "daily", "time": "21:00"}})).json()
    )["automation"]
    stricter = (await (await api.patch(path, json={"permission_mode": "plan"})).json())[
        "automation"
    ]

    assert renamed["name"] == "Build watch" and renamed["next_run"] == created["next_run"]
    assert moved["schedule"] == {"kind": "daily", "time": "21:00"}
    assert moved["next_run"] == _at(2, 21)
    assert stricter["permission_mode"] == "plan" and stricter["next_run"] == _at(2, 21)
    assert _stored(api)["automations"][0]["name"] == "Build watch"


@pytest.mark.asyncio
async def test_pausing_clears_the_next_run_and_resuming_counts_from_now(api, service):
    created = await _create(api)
    path = f"/api/automations/{created['id']}"

    paused = (await (await api.patch(path, json={"enabled": False})).json())["automation"]
    service.clock.advance(hours=5)
    resumed = (await (await api.patch(path, json={"enabled": True})).json())["automation"]

    assert paused["enabled"] is False and paused["next_run"] is None
    assert resumed["enabled"] is True
    assert resumed["next_run"] == _stamp(START + timedelta(hours=6))


@pytest.mark.asyncio
async def test_patch_refuses_bad_fields_unknown_ids_and_empty_changes(api, service):
    created = await _create(api)
    path = f"/api/automations/{created['id']}"

    empty = await api.patch(path, json={})
    unnamed = await api.patch(path, json={"name": "  "})
    invalid = await api.patch(path, json={"schedule": {"kind": "interval", "minutes": -1}})
    missing = await api.patch("/api/automations/nope", json={"name": "x"})

    assert [empty.status, unnamed.status, invalid.status, missing.status] == [400, 400, 400, 404]
    assert await _listed(api) == [created]


@pytest.mark.asyncio
async def test_delete_removes_the_automation_and_is_refused_for_an_unknown_id(api, service):
    kept = await _create(api, name="Kept")
    gone = await _create(api, name="Gone")

    deleted = await api.delete(f"/api/automations/{gone['id']}")
    again = await api.delete(f"/api/automations/{gone['id']}")

    assert deleted.status == 200 and await deleted.json() == {"ok": True}
    assert again.status == 404
    assert [item["name"] for item in await _listed(api)] == ["Kept"]
    assert kept["id"] != gone["id"]


@pytest.mark.asyncio
async def test_an_unknown_id_is_refused_without_creating_the_store(api, service):
    patched = await api.patch("/api/automations/nope", json={"name": "x"})
    deleted = await api.delete("/api/automations/nope")
    ran = await api.post("/api/automations/nope/run")

    assert [patched.status, deleted.status, ran.status] == [404, 404, 404]
    assert not (api.home / ".koder").exists()


# -- the scheduler ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_due_automation_is_started_exactly_once_in_its_project(api, service):
    created = await _create(api, name="Build watch", prompt="Check the build")

    assert await _tick(service) == 0
    service.clock.advance(minutes=59, seconds=59)
    assert await _tick(service) == 0
    service.clock.advance(seconds=1)
    assert await _tick(service) == 1
    assert await _tick(service) == 0

    [session] = service.recorder.sessions
    assert session.options.cwd == str(api.project.resolve())
    assert session.options.name == "Build watch"
    assert session.options.env == {"KODER_PERMISSION_MODE": "default"}
    assert session.sent == [{"type": "submit", "text": "Check the build", "images": []}]
    [listed] = await _listed(api)
    assert listed["last_run"] == {
        "at": _stamp(START + timedelta(hours=1)),
        "trigger": "schedule",
        "session_id": session.session_id,
        "outcome": "started",
    }
    assert listed["runs"] == [listed["last_run"]] and listed["activity"] == "running"
    assert listed["next_run"] == _stamp(START + timedelta(hours=2))
    assert listed["id"] == created["id"]
    assert api.app[SUPERVISOR].drafts == {}


@pytest.mark.asyncio
async def test_a_run_uses_the_mode_the_automation_names_and_never_the_configured_one(
    api, service, monkeypatch
):
    (api.home / ".koder").mkdir()
    (api.home / ".koder" / "config.yaml").write_text("harness:\n  permission_mode: bypass\n")
    monkeypatch.setenv("KODER_PERMISSION_MODE", "bypass")
    await _create(api, name="Asks")
    await _create(api, name="Plans", permission_mode="plan")
    await _create(api, name="Trusted", permission_mode="bypass")

    service.clock.advance(hours=1)
    assert await _tick(service) == 3

    modes = {
        session.options.name: session.options.env["KODER_PERMISSION_MODE"]
        for session in service.recorder.sessions
    }
    assert modes == {"Asks": "default", "Plans": "plan", "Trusted": "bypass"}
    assert len({session.session_id for session in service.recorder.sessions}) == 3


@pytest.mark.asyncio
async def test_an_occurrence_is_skipped_while_the_last_run_is_still_in_flight(api, service):
    await _create(api)
    service.clock.advance(hours=1)
    assert await _tick(service) == 1
    [session] = service.recorder.sessions

    for state in ("running", "needs_input", "starting"):
        session.state = state
        service.clock.advance(hours=1)
        assert await _tick(service) == 0
    [listed] = await _listed(api)
    assert len(listed["runs"]) == 1 and listed["activity"] == "starting"
    assert listed["next_run"] == _stamp(START + timedelta(hours=5))

    session.state = "idle"
    service.clock.advance(hours=1)
    assert await _tick(service) == 1
    assert len(service.recorder.sessions) == 2
    assert (await _listed(api))[0]["activity"] == "running"


@pytest.mark.asyncio
async def test_a_disabled_automation_never_runs(api, service):
    off = await _create(api, name="Off", enabled=False)
    paused = await _create(api, name="Paused")
    await api.patch(f"/api/automations/{paused['id']}", json={"enabled": False})

    for _ in range(4):
        service.clock.advance(hours=1)
        assert await _tick(service) == 0

    assert service.recorder.sessions == []
    assert [item["next_run"] for item in await _listed(api)] == [None, None]
    assert off["next_run"] is None


@pytest.mark.asyncio
async def test_runs_missed_while_the_gateway_was_not_running_are_not_replayed(api, service):
    await _create(api, name="Hourly")
    await _create(api, name="Daily", schedule={"kind": "daily", "time": "10:00"})
    await _create(api, name="Cron", schedule={"kind": "cron", "expression": "*/30 * * * *"})

    # The machine sleeps through several occurrences of each.
    service.clock.advance(hours=3, minutes=20)
    assert await _tick(service) == 0

    upcoming = {item["name"]: item["next_run"] for item in await _listed(api)}
    assert upcoming == {"Hourly": _at(2, 13), "Daily": _at(3, 10), "Cron": _at(2, 12, 30)}
    assert service.recorder.sessions == []
    # From then on the schedule is kept again.
    service.clock.advance(minutes=10)
    assert await _tick(service) == 1
    assert service.recorder.sessions[0].options.name == "Cron"


@pytest.mark.asyncio
async def test_a_tick_that_comes_a_little_late_still_starts_the_run(api, service):
    await _create(api)

    service.clock.advance(hours=1, minutes=9)
    assert await _tick(service) == 1

    [listed] = await _listed(api)
    assert listed["last_run"]["outcome"] == "started"
    # An interval keeps its phase: the next run is on the hour, not an hour from now.
    assert listed["next_run"] == _stamp(START + timedelta(hours=2))


@pytest.mark.asyncio
async def test_a_start_that_fails_is_recorded_with_its_reason(api, service):
    await _create(api, name="Spawn")
    service.recorder.failure = OSError("no interpreter")
    service.clock.advance(hours=1)
    assert await _tick(service) == 1

    [listed] = await _listed(api)
    assert listed["last_run"] == {
        "at": _stamp(START + timedelta(hours=1)),
        "trigger": "schedule",
        "session_id": None,
        "outcome": "failed",
        "error": "no interpreter",
    }
    assert listed["activity"] is None and api.app[SUPERVISOR].drafts == {}
    # A failed start does not stop the schedule.
    service.recorder.failure = None
    service.clock.advance(hours=1)
    assert await _tick(service) == 1
    assert [run["outcome"] for run in (await _listed(api))[0]["runs"]] == ["started", "failed"]


@pytest.mark.asyncio
async def test_a_worker_that_never_becomes_ready_is_stopped_and_counted_as_failed(api, service):
    await _create(api)
    service.recorder.not_ready = SessionError("The session could not start.")

    service.clock.advance(hours=1)
    assert await _tick(service) == 1

    [session] = service.recorder.sessions
    [listed] = await _listed(api)
    assert listed["last_run"]["outcome"] == "failed"
    assert listed["last_run"]["error"] == "The session could not start."
    assert listed["last_run"]["session_id"] is None
    assert session.closed and session.session_id not in api.app[SUPERVISOR].sessions


@pytest.mark.asyncio
async def test_a_project_directory_that_is_gone_fails_the_run_before_a_worker_starts(
    api, service, tmp_path
):
    project = tmp_path / "short-lived"
    project.mkdir()
    await _create(api, cwd=str(project))
    project.rmdir()

    service.clock.advance(hours=1)
    assert await _tick(service) == 1

    [listed] = await _listed(api)
    assert listed["last_run"]["outcome"] == "failed"
    assert "The project directory is unavailable" in listed["last_run"]["error"]
    assert service.recorder.sessions == []


@pytest.mark.asyncio
async def test_two_gateways_sharing_a_home_start_one_occurrence_once(api, service):
    await _create(api)
    other = automations.Automations(api.app[SUPERVISOR], clock=service.clock)
    service.clock.advance(hours=1)

    first, second = await asyncio.gather(service.tick(), other.tick())
    await asyncio.gather(*first, *second)

    assert len(first) + len(second) == 1
    assert len(service.recorder.sessions) == 1


# -- run now ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_now_starts_a_session_and_leaves_the_schedule_alone(api, service):
    created = await _create(api, enabled=False, permission_mode="acceptEdits")
    service.clock.advance(minutes=7)

    response = await api.post(f"/api/automations/{created['id']}/run")
    payload = await response.json()

    assert response.status == 200, payload
    [session] = service.recorder.sessions
    assert payload["run"] == {
        "at": _stamp(START + timedelta(minutes=7)),
        "trigger": "manual",
        "session_id": session.session_id,
        "outcome": "started",
    }
    assert session.options.env == {"KODER_PERMISSION_MODE": "acceptEdits"}
    assert payload["automation"]["last_run"] == payload["run"]
    assert payload["automation"]["enabled"] is False and payload["automation"]["next_run"] is None


@pytest.mark.asyncio
async def test_run_now_is_refused_while_a_run_is_in_flight(api, service):
    created = await _create(api)
    path = f"/api/automations/{created['id']}/run"
    assert (await api.post(path)).status == 200

    refused = await api.post(path)

    assert refused.status == 409
    assert (await refused.json())["error"] == "This automation is already running."
    assert len(service.recorder.sessions) == 1
    service.recorder.sessions[0].state = "idle"
    assert (await api.post(path)).status == 200
    [listed] = await _listed(api)
    assert listed["next_run"] == created["next_run"]


@pytest.mark.asyncio
async def test_run_now_reports_a_failed_start_in_the_record(api, service):
    created = await _create(api)
    service.recorder.failure = SessionError("The session is not running.")

    payload = await (await api.post(f"/api/automations/{created['id']}/run")).json()

    assert payload["run"]["outcome"] == "failed"
    assert payload["run"]["error"] == "The session is not running."
    assert payload["automation"]["activity"] is None


@pytest.mark.asyncio
async def test_only_the_last_twenty_runs_are_kept_newest_first(api, service):
    created = await _create(api)
    path = f"/api/automations/{created['id']}/run"

    for _ in range(automations.RUN_HISTORY + 3):
        service.clock.advance(minutes=1)
        assert (await api.post(path)).status == 200
        service.recorder.sessions[-1].state = "idle"

    [listed] = await _listed(api)
    stamps = [run["at"] for run in listed["runs"]]
    assert len(stamps) == automations.RUN_HISTORY and stamps == sorted(stamps, reverse=True)
    assert listed["last_run"]["at"] == _stamp(START + timedelta(minutes=23))
    assert len(_stored(api)["automations"][0]["runs"]) == automations.RUN_HISTORY


# -- the file ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_damaged_file_is_reported_and_left_alone(api, service):
    folder = api.home / ".koder"
    folder.mkdir()
    (folder / "web-automations.json").write_text("{not json")

    listed = await api.get("/api/automations")
    created = await api.post("/api/automations", json={"prompt": "x", "schedule": HOURLY})

    assert listed.status == 409 and created.status == 409
    assert "not valid JSON" in (await listed.json())["error"]
    assert (folder / "web-automations.json").read_text() == "{not json"
    with pytest.raises(automations.StoreError):
        await service.tick()


@pytest.mark.asyncio
async def test_entries_the_gateway_does_not_understand_are_kept_as_written(api, service):
    folder = api.home / ".koder"
    folder.mkdir()
    foreign = [
        {"id": "handmade", "prompt": "No schedule"},
        "a note",
        {"id": "odd", "prompt": "p", "cwd": "/", "schedule": {"kind": "interval", "minutes": 0}},
    ]
    (folder / "web-automations.json").write_text(
        json.dumps({"note": "mine", "automations": foreign})
    )

    created = await _create(api)
    service.clock.advance(hours=1)
    assert await _tick(service) == 1

    stored = _stored(api)
    assert stored["note"] == "mine" and stored["automations"][:3] == foreign
    assert [item["id"] for item in await _listed(api)] == [created["id"]]


@pytest.mark.asyncio
async def test_the_terminal_loop_file_is_never_written(api, service):
    created = await _create(api)
    service.clock.advance(hours=1)
    await _tick(service)
    await api.post(f"/api/automations/{created['id']}/run")
    await api.delete(f"/api/automations/{created['id']}")

    names = sorted(path.name for path in (api.home / ".koder").iterdir())
    assert names == ["web-automations.json", "web-automations.json.lock"]


# -- the timer --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_schedule_is_kept_while_the_gateway_serves(api, service, monkeypatch):
    assert service.running
    # Restart the timer with a short beat so the test does not wait twenty seconds.
    await service.close()
    assert not service.running
    monkeypatch.setattr(automations, "TICK_SECONDS", 0.01)
    await _create(api, schedule={"kind": "interval", "minutes": 1})
    service.clock.advance(minutes=1)

    service.start()
    for _ in range(500):
        if service.recorder.sessions and (await _listed(api))[0]["runs"]:
            break
        await asyncio.sleep(0.01)

    assert service.running and len(service.recorder.sessions) == 1
    assert (await _listed(api))[0]["last_run"]["trigger"] == "schedule"
    await service.close()
    assert not service.running


@pytest.mark.asyncio
async def test_the_timer_stops_with_the_gateway(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer

    from koder_agent.web.server import create_app
    from koder_agent.web.supervisor import Supervisor

    app = create_app(Supervisor(log_dir=tmp_path / "logs"), token="t", cwd=str(tmp_path))
    service = app[automations.AUTOMATIONS]
    assert not service.running

    async with TestClient(TestServer(app)):
        assert service.running

    assert not service.running
