"""``/api/library``: pins, the archive, read marks, copies, exports and search."""

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.web.api.library import flags_path
from koder_agent.web.http import SUPERVISOR
from koder_agent.web.supervisor import LiveSession, SessionOptions

STEERED_OUTPUT = (
    "a\nb\nExit code: 0\n\n[Queued user input]\n"
    "The user submitted the following input while this tool was running. "
    "Treat it as additional user instruction now that the tool result is available.\n"
    "1. also check the changelog"
)


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": [{"type": "output_text", "text": text}]}


def call(call_id, name, **arguments):
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
    }


def result(call_id, text):
    return {"type": "function_call_output", "call_id": call_id, "output": text}


async def seed(session_id, items, *, title=None, cwd=None, agent=None):
    """Store a session the way the runtime does."""
    session = EnhancedSQLiteSession(session_id=session_id)
    try:
        await session.add_items(items)
        if title:
            await session.set_title(title)
    finally:
        session.close()
    if cwd:
        await EnhancedSQLiteSession.record_session_cwd(session_id, cwd)
    if agent:
        await EnhancedSQLiteSession.record_session_agent(session_id, agent)


async def stored_items(session_id):
    session = EnhancedSQLiteSession(session_id=session_id)
    try:
        return await session.get_items()
    finally:
        session.close()


def database(client):
    return sqlite3.connect(client.home / ".koder" / "koder.db")


def age(client, session_id, days):
    """Date everything a session stored ``days`` days back."""
    moment = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    with database(client) as connection:
        connection.execute(
            "UPDATE agent_messages SET created_at = ? WHERE session_id = ?", (moment, session_id)
        )
        connection.execute(
            "UPDATE agent_sessions SET created_at = ?, updated_at = ? WHERE session_id = ?",
            (moment, moment, session_id),
        )
    connection.close()


def saved_flags(client):
    return json.loads((client.home / ".koder" / "web-sessions.json").read_text())["sessions"]


async def flags(client):
    return (await (await client.get("/api/library")).json())["sessions"]


async def listed(client):
    sessions = (await (await client.get("/api/sessions")).json())["sessions"]
    return {item["id"]: item for item in sessions}


async def search(client, query, **params):
    response = await client.get("/api/library/search", params={"q": query, **params})
    assert response.status == 200, await response.text()
    return await response.json()


async def found(client, query, **params):
    """Session, role and snippet of every match, in the order returned."""
    matches = (await search(client, query, **params))["matches"]
    return [(match["session"], match["role"], match["snippet"]) for match in matches]


def running(client, tmp_path, session_id):
    """Give a session a runtime entry that has not exited, without starting a process."""
    live = LiveSession(session_id, SessionOptions(cwd=str(client.project)), log_dir=tmp_path)
    client.app[SUPERVISOR].sessions[session_id] = live
    return live


async def eventually(check):
    deadline = asyncio.get_running_loop().time() + 5
    while not check():
        assert asyncio.get_running_loop().time() < deadline, "the condition never held"
        await asyncio.sleep(0.01)


# -- flags -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_session_is_pinned_archived_and_marked_read_and_only_set_flags_are_listed(api):
    await seed("alpha", [user("hello")])
    await seed("beta", [user("hello")])
    assert await flags(api) == {}

    pinned = await api.patch("/api/library/alpha", json={"pinned": True})
    assert pinned.status == 200
    assert await pinned.json() == {
        "pinned": True,
        "archived": False,
        "archived_at": None,
        "read_at": None,
    }

    both = await (
        await api.patch("/api/library/alpha", json={"archived": True, "read": True})
    ).json()
    assert both["pinned"] is True and both["archived"] is True
    for stamp in (both["archived_at"], both["read_at"]):
        moment = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        assert abs((datetime.now(timezone.utc) - moment).total_seconds()) < 60

    assert await flags(api) == {"alpha": both}
    assert saved_flags(api) == {
        "alpha": {"pinned": True, "archived_at": both["archived_at"], "read_at": both["read_at"]}
    }

    cleared = await api.patch("/api/library/alpha", json={"pinned": False, "archived": False})
    assert await cleared.json() == {
        "pinned": False,
        "archived": False,
        "archived_at": None,
        "read_at": both["read_at"],
    }
    assert saved_flags(api) == {"alpha": {"read_at": both["read_at"]}}


@pytest.mark.asyncio
async def test_a_session_without_flags_left_is_no_longer_listed(api):
    await seed("alpha", [user("hello")])
    await api.patch("/api/library/alpha", json={"pinned": True})

    await api.patch("/api/library/alpha", json={"pinned": False})

    assert await flags(api) == {}
    assert saved_flags(api) == {}


@pytest.mark.asyncio
async def test_archiving_again_keeps_the_first_archive_time(api):
    await seed("alpha", [user("hello")])
    await api.patch("/api/library/alpha", json={"archived": True})
    stored = saved_flags(api)
    stored["alpha"]["archived_at"] = "2026-01-02T03:04:05Z"
    flags_path().write_text(json.dumps({"sessions": stored}))

    again = await (await api.patch("/api/library/alpha", json={"archived": True})).json()

    assert again["archived_at"] == "2026-01-02T03:04:05Z"


@pytest.mark.asyncio
async def test_flags_refuse_unknown_sessions_and_values_that_are_not_flags(api):
    await seed("alpha", [user("hello")])

    unknown = await api.patch("/api/library/nobody", json={"pinned": True})
    assert unknown.status == 404 and (await unknown.json())["error"] == "No such session."

    for body in (
        {},
        {"pinned": None},
        {"pinned": "yes"},
        {"archived": 1},
        {"read": False},
        {"read": "now"},
        {"title": "not a flag"},
    ):
        refused = await api.patch("/api/library/alpha", json=body)
        assert refused.status == 400, body
    not_an_object = await api.patch("/api/library/alpha", json=["pinned"])
    assert not_an_object.status == 400

    assert await flags(api) == {} and not flags_path().exists()


@pytest.mark.asyncio
async def test_a_new_session_can_be_flagged_before_it_has_any_history(api):
    draft = (await (await api.post("/api/sessions", json={})).json())["id"]

    marked = await api.patch(f"/api/library/{draft}", json={"pinned": True, "read": True})

    assert marked.status == 200
    assert (await flags(api))[draft]["pinned"] is True


@pytest.mark.asyncio
async def test_deleting_a_session_through_the_session_api_drops_its_flags(api):
    await seed("alpha", [user("hello")])
    await seed("beta", [user("hello")])
    await api.patch("/api/library/alpha", json={"pinned": True, "archived": True, "read": True})
    await api.patch("/api/library/beta", json={"pinned": True})

    deleted = await api.delete("/api/sessions/alpha")

    assert deleted.status == 200 and (await deleted.json())["removed"] is True
    # The file is cleaned without anyone asking for the flags again.
    await eventually(lambda: set(saved_flags(api)) == {"beta"})
    assert set(await flags(api)) == {"beta"}


@pytest.mark.asyncio
async def test_flags_of_a_session_deleted_elsewhere_are_dropped_when_flags_are_listed(api):
    from koder_agent.web import store

    await seed("alpha", [user("hello")])
    await seed("beta", [user("hello")])
    for session_id in ("alpha", "beta"):
        await api.patch(f"/api/library/{session_id}", json={"pinned": True})
    assert await store.delete_session("alpha")  # Not through the gateway: no event.
    assert set(saved_flags(api)) == {"alpha", "beta"}

    assert set(await flags(api)) == {"beta"}
    assert set(saved_flags(api)) == {"beta"}


@pytest.mark.asyncio
async def test_a_damaged_flags_file_reads_as_empty_and_the_next_change_replaces_it(api):
    await seed("alpha", [user("hello")])
    flags_path().parent.mkdir(parents=True, exist_ok=True)
    flags_path().write_text("{not json")
    assert await flags(api) == {}

    flags_path().write_text(json.dumps({"sessions": {"alpha": {"pinned": "yes", "read_at": 7}}}))
    assert await flags(api) == {}

    assert (await api.patch("/api/library/alpha", json={"pinned": True})).status == 200
    assert saved_flags(api) == {"alpha": {"pinned": True}}


# -- copies --------------------------------------------------------------------------

CONVERSATION = [
    user("list the files"),
    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "I should look"}]},
    call("c1", "run_shell", command="ls"),
    result("c1", "a.txt\nb.txt\nExit code: 0"),
    assistant("There are two files."),
    user("now count the lines"),
    call("c2", "run_shell", command="wc -l a.txt"),
    result("c2", "3 a.txt\nExit code: 0"),
    assistant("a.txt has three lines."),
    user("thanks"),
    assistant("You are welcome."),
]


@pytest.mark.asyncio
async def test_a_fork_is_a_new_listed_session_holding_the_same_conversation(api):
    await seed("alpha", CONVERSATION, title="Count lines", cwd=str(api.project), agent="Explore")
    source = EnhancedSQLiteSession(session_id="alpha")
    await source.record_tool_call_started("c9", "run_shell", '{"command": "sleep 60"}')
    source.close()
    before = await listed(api)

    response = await api.post("/api/library/alpha/fork", json={})

    assert response.status == 201
    copy = (await response.json())["id"]
    assert copy != "alpha"
    datetime.strptime(copy, "%Y-%m-%dT%H:%M:%S.%f")  # The runtime's own id format.
    assert await stored_items(copy) == CONVERSATION

    sessions = await listed(api)
    assert set(sessions) == {"alpha", copy}
    item = sessions[copy]
    assert (item["title"], item["cwd"], item["agent"]) == (
        "Count lines (copy)",
        str(api.project),
        "Explore",
    )
    assert (item["messages"], item["state"]) == (len(CONVERSATION), "stored")

    # The source is as it was, and its journal of started tool calls stays its own.
    assert await stored_items("alpha") == CONVERSATION
    assert sessions["alpha"] == before["alpha"]
    with database(api) as connection:
        journal = connection.execute("SELECT session_id FROM koder_pending_tool_calls").fetchall()
    connection.close()
    assert journal == [("alpha",)]
    assert await flags(api) == {}


@pytest.mark.asyncio
async def test_a_fork_can_stop_after_a_number_of_turns_and_take_its_own_title(api):
    goal = user("[Goal continuation]\n\nkeep going")
    items = [*CONVERSATION[:5], goal, assistant("Still counting."), *CONVERSATION[5:]]
    await seed("alpha", items, title="Count lines")

    async def fork(**body):
        response = await api.post("/api/library/alpha/fork", json=body)
        assert response.status == 201, await response.text()
        return (await response.json())["id"]

    one = await fork(upto=1, title="  Only the listing  ")
    two = await fork(upto=2)
    everything = await fork(upto=50)

    # A goal continuation is the runtime speaking: it opens no turn of its own.
    assert await stored_items(one) == items[:7]
    assert await stored_items(two) == items[:11]
    assert await stored_items(everything) == items
    sessions = await listed(api)
    assert sessions[one]["title"] == "Only the listing"
    assert sessions[two]["title"] == "Count lines (copy)"
    assert len({one, two, everything}) == 3


@pytest.mark.asyncio
async def test_a_fork_of_an_untitled_session_stays_untitled_and_long_titles_still_fit(api):
    await seed("plain", [user("hello")])
    await seed("long", [user("hello")], title="t" * 200)

    plain = (await (await api.post("/api/library/plain/fork", json={})).json())["id"]
    long = (await (await api.post("/api/library/long/fork", json={})).json())["id"]

    sessions = await listed(api)
    assert sessions[plain]["title"] is None
    assert sessions[long]["title"] == "t" * 193 + " (copy)"


@pytest.mark.asyncio
async def test_a_fork_keeps_injected_context_out_of_the_transcript(api):
    from koder_agent.harness.prompt_context import (
        InitialContext,
        assemble_user_turn,
        prepare_user_turn,
    )

    turn = prepare_user_turn(
        "rename the module", initial_context=InitialContext(text="AGENTS.md: always run ruff")
    )
    first, layout = assemble_user_turn(turn)
    items = [first, assistant("Renamed."), user("and the tests"), assistant("Done.")]
    session = EnhancedSQLiteSession(session_id="alpha")
    await session.stage_prompt_layout(layout)
    await session.add_items(items)
    session.close()

    copy = (await (await api.post("/api/library/alpha/fork", json={"upto": 1})).json())["id"]

    # The context block is copied for the model and still not shown as typed.
    assert await stored_items(copy) == items[:2]
    snapshot = (await (await api.get(f"/api/sessions/{copy}")).json())["snapshot"]
    assert [block["text"] for block in snapshot["blocks"]] == ["rename the module", "Renamed."]


@pytest.mark.asyncio
async def test_fork_refuses_unknown_sessions_drafts_and_bad_input(api):
    await seed("alpha", [user("hello")])
    draft = (await (await api.post("/api/sessions", json={})).json())["id"]

    assert (await api.post("/api/library/nobody/fork", json={})).status == 404
    assert (await api.post(f"/api/library/{draft}/fork", json={})).status == 404
    for body in (
        {"upto": 0},
        {"upto": -1},
        {"upto": "2"},
        {"upto": True},
        {"upto": 1.5},
        {"title": 5},
        {"title": "t" * 201},
    ):
        refused = await api.post("/api/library/alpha/fork", json=body)
        assert refused.status == 400, body

    assert set(await listed(api)) == {"alpha", draft}


# -- exports -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_markdown_export_is_a_readable_transcript(api):
    noisy = "\n".join(f"line {number}" for number in range(40)) + "\n```\nstill output"
    items = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "list the files"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ],
        },
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "private thought"}]},
        call("c1", "run_shell", command="ls"),
        result("c1", "a.txt\nb.txt\nExit code: 0"),
        call("c2", "read_file", path="big.log"),
        result("c2", noisy),
        call("c3", "run_shell", command="sleep 60"),
        assistant("There are **two** files."),
        user("thanks"),
        assistant("You are welcome."),
    ]
    await seed("alpha", items, title="Count: the/lines?", cwd="/work/project")

    response = await api.get("/api/library/alpha/export", params={"format": "markdown"})

    assert response.status == 200
    exported = await response.json()
    assert (exported["filename"], exported["mime"]) == ("Count-the-lines.md", "text/markdown")
    content = exported["content"]
    head, _, body = content.partition("\n## ")
    assert head.splitlines()[0] == "# Count: the/lines?"
    assert "- Session: `alpha`" in head and "- Project: `/work/project`" in head
    assert f"- Date: {datetime.now(timezone.utc):%Y-%m-%d}" in head
    assert [line for line in content.splitlines() if line.startswith("## ")] == [
        "## You",
        "## Koder",
        "## You",
        "## Koder",
    ]
    assert "list the files\n\n_1 image attached_" in body
    assert '```\nrun_shell {"command": "ls"}\na.txt\nb.txt\nExit code: 0\n```' in body
    # Long output is cut, says so, and cannot close its own fence early.
    assert "line 11\n… " in body and "line 12" not in body and "more characters\n```" in body
    assert 'run_shell {"command": "sleep 60"} [interrupted]' in body
    assert "There are **two** files." in body and body.rstrip().endswith("You are welcome.")
    assert "private thought" not in content


@pytest.mark.asyncio
async def test_a_fence_in_tool_output_does_not_end_the_exported_block(api):
    await seed(
        "alpha",
        [user("show it"), call("c1", "read_file", path="x.md"), result("c1", "```\ncode\n```")],
    )

    content = (await (await api.get("/api/library/alpha/export")).json())["content"]

    assert '````\nread_file {"path": "x.md"}\n```\ncode\n```\n````' in content


@pytest.mark.asyncio
async def test_json_export_holds_the_transcript_blocks_and_what_the_list_knows(api):
    from koder_agent.web import store

    await seed("alpha", CONVERSATION, title="Count lines", cwd="/work/project", agent="Explore")

    response = await api.get("/api/library/alpha/export", params={"format": "json"})

    exported = await response.json()
    assert (exported["filename"], exported["mime"]) == ("Count-lines.json", "application/json")
    document = json.loads(exported["content"])
    blocks, omitted = await store.stored_history("alpha")
    assert document["blocks"] == blocks and document["omitted"] == omitted == 0
    assert [block["kind"] for block in document["blocks"]][:4] == [
        "user",
        "reasoning",
        "tool",
        "assistant",
    ]
    summary = (await listed(api))["alpha"]
    assert document["session"] == {
        name: summary[name] for name in ("id", "title", "cwd", "agent", "created_at", "updated_at")
    }
    datetime.strptime(document["exported_at"], "%Y-%m-%dT%H:%M:%SZ")


@pytest.mark.asyncio
async def test_an_export_is_named_after_the_session_when_it_has_no_title(api):
    await seed("2026-11-22T10:00:00.000", [user("你好")], title=None)
    await seed("beta", [user("hello")], title="修复 登录/错误")

    untitled = await (await api.get("/api/library/2026-11-22T10:00:00.000/export")).json()
    chinese = await (await api.get("/api/library/beta/export")).json()

    assert untitled["filename"] == "2026-11-22T10-00-00.000.md"
    assert untitled["content"].startswith("# Untitled session\n")
    assert chinese["filename"] == "修复-登录-错误.md"


@pytest.mark.asyncio
async def test_export_refuses_unknown_formats_and_sessions(api):
    await seed("alpha", [user("hello")])

    assert (await api.get("/api/library/alpha/export", params={"format": "pdf"})).status == 400
    assert (await api.get("/api/library/nobody/export")).status == 404


# -- search --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_finds_what_the_person_and_the_model_wrote_ignoring_case(api):
    lead = "The deploy step failed twice before anyone looked at the logs, and then "
    tail = " turned out to be the reason, which nobody had expected at all " * 4
    await seed(
        "alpha",
        [
            user("Why is the Authentication middleware slow?"),
            assistant(f"{lead}the TOKEN cache{tail}"),
        ],
        title="Slow requests",
        cwd="/work/api",
    )

    typed = await search(api, "authentication MIDDLEWARE")
    assert typed["truncated"] is False
    (match,) = typed["matches"]
    assert match == {
        "session": "alpha",
        "title": "Slow requests",
        "cwd": "/work/api",
        "role": "user",
        "snippet": "Why is the Authentication middleware slow?",
        "updated_at": (await listed(api))["alpha"]["updated_at"],
        "archived": False,
    }

    (answer,) = (await search(api, "token cache"))["matches"]
    assert answer["role"] == "assistant"
    snippet = answer["snippet"]
    assert snippet.startswith("…") and snippet.endswith("…") and "the TOKEN cache" in snippet
    assert 150 <= len(snippet) <= 170 and "\n" not in snippet

    assert await found(api, "nothing like this") == []


@pytest.mark.asyncio
async def test_search_reads_no_tool_calls_tool_output_or_reasoning(api):
    await seed(
        "alpha",
        [
            user("run it"),
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "zebra thought"}]},
            call("c1", "run_shell", command="echo zebra-argument"),
            result("c1", "zebra-output\nExit code: 0"),
            {"role": "tool", "tool_call_id": "c2", "content": "zebra legacy tool message"},
            {"role": "system", "content": "zebra system prompt"},
            assistant("Done."),
        ],
    )

    assert await found(api, "zebra") == []
    assert await found(api, "run_shell") == []
    assert await found(api, "function_call") == []
    assert await found(api, "output_text") == []


@pytest.mark.asyncio
async def test_search_finds_a_message_sent_while_a_tool_was_running(api):
    await seed(
        "alpha",
        [user("run it"), call("c1", "run_shell", command="ls"), result("c1", STEERED_OUTPUT)],
    )

    assert await found(api, "CHANGELOG") == [("alpha", "user", "also check the changelog")]
    assert await found(api, "Exit code") == []
    assert await found(api, "additional user instruction") == []


@pytest.mark.asyncio
async def test_search_lists_sessions_by_recency_with_their_newest_matches_first(api):
    await seed("old", [user("otter one"), assistant("otter two")], title="Old")
    await seed("new", [user(f"otter {number}") for number in range(1, 6)], title="New otter notes")
    await seed("named", [user("nothing here")], title="About an Otter")
    await seed("subagent-1", [user("otter in a sub-agent")])
    age(api, "old", 3)
    age(api, "named", 2)

    assert await found(api, "otter") == [
        ("new", "title", "New otter notes"),
        ("new", "user", "otter 5"),
        ("new", "user", "otter 4"),
        ("new", "user", "otter 3"),
        ("named", "title", "About an Otter"),
        ("old", "assistant", "otter two"),
        ("old", "user", "otter one"),
    ]


@pytest.mark.asyncio
async def test_search_limits_its_results_and_says_when_more_exist(api):
    await seed("alpha", [user("otter one"), assistant("otter two")])
    await seed("beta", [user("otter three")])
    age(api, "alpha", 1)

    first = await search(api, "otter", limit=2)
    assert [match["session"] for match in first["matches"]] == ["beta", "alpha"]
    assert first["truncated"] is True

    everything = await search(api, "otter", limit=3)
    assert len(everything["matches"]) == 3 and everything["truncated"] is False

    for params in (
        {"q": "o"},
        {"q": "   o   "},
        {"q": ""},
        {},
        {"q": "o" * 201},
        {"q": "otter", "limit": "0"},
        {"q": "otter", "limit": "101"},
        {"q": "otter", "limit": "many"},
        {"q": "otter", "limit": "-3"},
    ):
        refused = await api.get("/api/library/search", params=params)
        assert refused.status == 400, params
    assert (await api.get("/api/library/search", params={"q": "o" * 200})).status == 200
    assert (await api.get("/api/library/search", params={"q": "ot", "limit": "100"})).status == 200


@pytest.mark.asyncio
async def test_search_finds_other_scripts_however_the_row_spells_them(api):
    await seed(
        "alpha",
        [
            user("请帮我修复登录页面的错误"),
            assistant("Привет! Сначала посмотрим RÉSUMÉ.md 😀 готово"),
            user("ΟΔΟΣ και οδός"),
        ],
    )
    # A writer that keeps characters outside ASCII as they are.
    with database(api) as connection:
        connection.execute("INSERT INTO agent_sessions (session_id) VALUES ('raw')")
        connection.execute(
            "INSERT INTO agent_messages (session_id, message_data) VALUES ('raw', ?)",
            (json.dumps(user("这里也有登录页面 und Übergröße"), ensure_ascii=False),),
        )
    connection.close()

    assert [match[0] for match in await found(api, "登录页面")] == ["raw", "alpha"]
    assert await found(api, "привет") == [
        ("alpha", "assistant", "Привет! Сначала посмотрим RÉSUMÉ.md 😀 готово")
    ]
    assert [match[:2] for match in await found(api, "résumé.MD")] == [("alpha", "assistant")]
    assert [match[:2] for match in await found(api, "😀 ГОТОВО")] == [("alpha", "assistant")]
    assert [match[:2] for match in await found(api, "οδοσ")] == [("alpha", "user")]
    assert [match[:2] for match in await found(api, "übergrÖSSE".replace("SS", "ß"))] == [
        ("raw", "user")
    ]
    assert await found(api, "登陆页面") == []
    assert await found(api, "résumés") == []


@pytest.mark.asyncio
async def test_search_takes_wildcards_quotes_and_backslashes_as_typed(api):
    await seed(
        "alpha",
        [
            user('set "retries" to 100% in C:\\Users\\fei\\app_config.json (résumé)'),
            assistant("Use 1000 retries and appXconfig! Done"),
        ],
    )

    assert [match[1] for match in await found(api, "100%")] == ["user"]
    assert [match[1] for match in await found(api, "app_config")] == ["user"]
    assert [match[1] for match in await found(api, '"retries"')] == ["user"]
    assert [match[1] for match in await found(api, "c:\\users\\fei")] == ["user"]
    assert [match[1] for match in await found(api, "appxconfig!")] == ["assistant"]
    assert await found(api, "%%") == []
    assert await found(api, "__") == []
    assert await found(api, "\\u00e9") == []


@pytest.mark.asyncio
async def test_search_reads_the_request_as_typed_not_the_context_around_it(api):
    from koder_agent.harness.prompt_context import (
        InitialContext,
        assemble_user_turn,
        prepare_user_turn,
    )

    turn = prepare_user_turn(
        "rename the module", initial_context=InitialContext(text="AGENTS.md: always run ruff")
    ).with_recalled_memory("the user prefers tabs")
    first, layout = assemble_user_turn(turn)
    session = EnhancedSQLiteSession(session_id="alpha")
    await session.stage_prompt_layout(layout)
    await session.add_items([first, assistant("Renamed.")])
    session.close()
    mention = '<file path="notes.txt">\nwalrus body\n</file>\n\nUser request: explain @notes.txt'
    await seed("beta", [user(mention), user("[Goal continuation]\n\nkeep the walrus going")])

    assert await found(api, "rename the module") == [("alpha", "user", "rename the module")]
    assert await found(api, "ruff") == []
    assert await found(api, "prefers tabs") == []
    assert await found(api, "explain @notes") == [("beta", "user", "explain @notes.txt")]
    assert await found(api, "walrus") == []


@pytest.mark.asyncio
async def test_search_marks_archived_sessions_and_matches_titles_alone(api):
    await api.patch("/api/sessions/named", json={"title": "Quarterly Cleanup"})
    await seed("alpha", [user("the quarterly numbers")])
    await api.patch("/api/library/alpha", json={"archived": True})
    age(api, "alpha", 1)

    matches = (await search(api, "quarterly"))["matches"]

    assert [(match["session"], match["role"], match["archived"]) for match in matches] == [
        ("named", "title", False),
        ("alpha", "user", True),
    ]
    assert matches[0]["snippet"] == "Quarterly Cleanup"


@pytest.mark.asyncio
async def test_search_answers_before_any_session_exists(api):
    assert await search(api, "anything") == {"matches": [], "truncated": False}


# -- archiving and deleting many -------------------------------------------------------


@pytest.mark.asyncio
async def test_archiving_listed_sessions_reports_the_unknown_and_keeps_earlier_times(api):
    for session_id in ("alpha", "beta", "gamma"):
        await seed(session_id, [user("hello")])
    await api.patch("/api/library/alpha", json={"archived": True, "pinned": True})
    earlier = (await flags(api))["alpha"]["archived_at"]

    response = await api.post(
        "/api/library/archive", json={"ids": ["alpha", "beta", "nobody", "beta"]}
    )

    assert response.status == 200
    assert await response.json() == {"archived": ["beta"], "missing": ["nobody"]}
    now = await flags(api)
    assert set(now) == {"alpha", "beta"}
    assert now["alpha"]["archived_at"] == earlier and now["beta"]["archived"] is True


@pytest.mark.asyncio
async def test_archiving_by_age_leaves_recent_pinned_and_busy_sessions(api, tmp_path, monkeypatch):
    from koder_agent.harness import session_presence

    for session_id in ("stale", "recent", "kept", "running", "terminal", "archived"):
        await seed(session_id, [user("hello")])
        if session_id != "recent":
            age(api, session_id, 45)
    age(api, "recent", 5)
    await api.patch("/api/library/kept", json={"pinned": True})
    await api.patch("/api/library/archived", json={"archived": True})
    running(api, tmp_path, "running")
    holder = session_presence.Holder(pid=1, kind="terminal", started_at=0.0)
    monkeypatch.setattr(
        session_presence,
        "holders",
        lambda ids: {"terminal": holder} if "terminal" in ids else {},
    )

    response = await api.post("/api/library/archive", json={"older_than_days": 30})

    assert await response.json() == {"archived": ["stale"], "missing": []}
    assert {name for name, entry in (await flags(api)).items() if entry["archived"]} == {
        "stale",
        "archived",
    }

    again = await api.post("/api/library/archive", json={"older_than_days": 3})
    assert await again.json() == {"archived": ["recent"], "missing": []}


@pytest.mark.asyncio
async def test_archive_requests_are_checked(api):
    await seed("alpha", [user("hello")])

    for body in (
        {},
        {"ids": ["alpha"], "older_than_days": 30},
        {"ids": []},
        {"ids": "alpha"},
        {"ids": ["alpha", 7]},
        {"ids": [""]},
        {"ids": ["x" * 129]},
        {"ids": [f"s{number}" for number in range(501)]},
        {"older_than_days": 0},
        {"older_than_days": 3651},
        {"older_than_days": "30"},
        {"older_than_days": 2.5},
        {"older_than_days": True},
    ):
        refused = await api.post("/api/library/archive", json=body)
        assert refused.status == 400, body

    assert await flags(api) == {}


@pytest.mark.asyncio
async def test_deleting_archived_sessions_spares_those_in_use_and_those_not_archived(
    api, tmp_path, monkeypatch
):
    from koder_agent.harness import session_presence

    for session_id in ("gone", "also-gone", "running", "terminal", "kept"):
        await seed(session_id, [user("hello")], title=session_id)
    draft = (await (await api.post("/api/sessions", json={})).json())["id"]
    await api.post(
        "/api/library/archive",
        json={"ids": ["gone", "also-gone", "running", "terminal", draft]},
    )
    await api.patch("/api/library/kept", json={"pinned": True})
    running(api, tmp_path, "running")
    holder = session_presence.Holder(pid=1, kind="terminal", started_at=0.0)
    monkeypatch.setattr(
        session_presence,
        "holders",
        lambda ids: {"terminal": holder} if "terminal" in ids else {},
    )
    events = []
    api.app[SUPERVISOR].index_listeners.add(events.append)

    response = await api.delete("/api/library/archived")

    assert response.status == 200
    outcome = await response.json()
    assert sorted(outcome["deleted"]) == sorted(["gone", "also-gone", draft])
    assert outcome["skipped"] == ["running", "terminal"]
    assert set(await listed(api)) == {"running", "terminal", "kept"}
    assert await stored_items("gone") == [] and await stored_items("kept") == [user("hello")]
    # Every other tab is told, and nothing is left of the deleted sessions' flags.
    removed = {event["session"]["id"] for event in events if event["op"] == "remove"}
    assert removed == {"gone", "also-gone", draft}
    assert set(saved_flags(api)) == {"running", "terminal", "kept"}
    assert {name for name, entry in (await flags(api)).items() if entry["archived"]} == {
        "running",
        "terminal",
    }

    nothing = await (await api.delete("/api/library/archived")).json()
    assert nothing == {"deleted": [], "skipped": ["running", "terminal"]}


def test_the_library_area_is_wired_with_the_others():
    from koder_agent.web.api import areas

    assert "library" in areas()
