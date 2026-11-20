from koder_agent.web.supervisor import SessionOptions, Snapshot


def _put(snapshot, identity, *, after=None, **fields):
    snapshot.apply(
        {"type": "block", "op": "put", "after": after, "block": {"id": identity, **fields}}
    )


def test_blocks_are_placed_after_their_predecessor_and_replaced_in_place():
    snapshot = Snapshot()
    _put(snapshot, "a", kind="user", text="hi")
    _put(snapshot, "c", kind="assistant", text="done")
    _put(snapshot, "b", after="a", kind="tool", status="running")
    _put(snapshot, "b", kind="tool", status="completed")

    blocks = snapshot.to_dict()["blocks"]

    assert [block["id"] for block in blocks] == ["a", "b", "c"]
    assert blocks[1]["status"] == "completed"


def test_what_a_turn_shows_next_follows_records_made_while_it_ran():
    snapshot = Snapshot()
    turn = {"type": "block", "op": "put", "turn": "t1"}
    snapshot.apply({**turn, "after": None, "block": {"id": "t1:text", "kind": "assistant"}})
    snapshot.apply({**turn, "after": "t1:text", "block": {"id": "t1:tool", "kind": "tool"}})
    # The approval's record and a steer message arrive while the tool waits.
    _put(snapshot, "b7-decision", kind="notice")
    _put(snapshot, "b8-steer", kind="user")
    snapshot.apply({**turn, "after": "t1:tool", "block": {"id": "t1:final", "kind": "assistant"}})
    # A section the display inserts between two of its own stays between them.
    snapshot.apply({**turn, "after": "t1:text", "block": {"id": "t1:agents", "kind": "agents"}})

    assert snapshot.order == [
        "t1:text",
        "t1:agents",
        "t1:tool",
        "b7-decision",
        "b8-steer",
        "t1:final",
    ]


def test_appended_text_removal_and_reordering_are_reduced():
    snapshot = Snapshot()
    _put(snapshot, "a", kind="assistant", text="Hel")
    _put(snapshot, "b", kind="tool")
    _put(snapshot, "c", kind="tool")
    snapshot.apply({"type": "block", "op": "append", "id": "a", "text": "lo"})
    snapshot.apply({"type": "block", "op": "append", "id": "missing", "text": "x"})
    snapshot.apply({"type": "block", "op": "order", "ids": ["a", "c", "b"]})
    snapshot.apply({"type": "block", "op": "remove", "id": "b"})
    snapshot.apply({"type": "block", "op": "remove", "id": "b"})

    blocks = snapshot.to_dict()["blocks"]

    assert [(block["id"], block.get("text")) for block in blocks] == [("a", "Hello"), ("c", None)]


def test_history_replaces_the_transcript_and_live_blocks_follow_it():
    snapshot = Snapshot()
    _put(snapshot, "stale", kind="notice")
    snapshot.apply(
        {"type": "history", "blocks": [{"id": "h0", "kind": "user", "text": "old"}], "omitted": 4}
    )
    _put(snapshot, "t1:x", kind="assistant", text="new")

    state = snapshot.to_dict()

    assert [block["id"] for block in state["blocks"]] == ["h0", "t1:x"]
    assert state["omitted"] == 4


def test_requests_open_and_close_and_an_exit_clears_what_was_pending():
    snapshot = Snapshot()
    snapshot.apply({"type": "mode", "mode": "running"})
    snapshot.apply({"type": "request", "op": "open", "id": "r1", "kind": "approval"})
    snapshot.apply({"type": "request", "op": "open", "id": "r2", "kind": "secret"})
    snapshot.apply({"type": "request", "op": "close", "id": "r1"})
    assert [request["id"] for request in snapshot.to_dict()["requests"]] == ["r2"]

    snapshot.apply({"type": "exit", "code": 0, "error": ""})

    state = snapshot.to_dict()
    assert state["requests"] == [] and state["mode"] == "closed" and state["exit"]["code"] == 0


def test_status_queue_commands_and_suggestion_keep_their_latest_value():
    snapshot = Snapshot()
    snapshot.apply({"type": "status", "status": {"model": "gpt-4.1"}})
    snapshot.apply({"type": "queue", "entries": [{"id": "q1", "text": "later", "held": True}]})
    snapshot.apply({"type": "commands", "commands": [{"name": "help"}], "agents": [{"name": "x"}]})
    snapshot.apply({"type": "suggestion", "text": "Run the tests"})
    snapshot.apply({"type": "activity", "activity": {"word": "Thinking"}})

    state = snapshot.to_dict()

    assert state["status"] == {"model": "gpt-4.1"} and state["queue"][0]["held"] is True
    assert state["commands"] == [{"name": "help"}] and state["agents"] == [{"name": "x"}]
    assert state["suggestion"] == "Run the tests" and state["activity"] == {"word": "Thinking"}


def test_session_options_become_the_same_flags_the_cli_accepts():
    options = SessionOptions(
        cwd="/repo",
        agent="Explore",
        bare=True,
        append_system_prompt="Be brief.",
        plugin_dirs=["/plugins/a", "/plugins/b"],
        channels="server:webhook",
        name="Release prep",
    )

    assert options.arguments("s-1") == [
        "--session",
        "s-1",
        "--agent",
        "Explore",
        "--bare",
        "--append-system-prompt",
        "Be brief.",
        "--plugin-dir",
        "/plugins/a",
        "--plugin-dir",
        "/plugins/b",
        "--channels",
        "server:webhook",
        "--name",
        "Release prep",
    ]
    assert SessionOptions(cwd="/repo").arguments("s-2") == ["--session", "s-2"]
