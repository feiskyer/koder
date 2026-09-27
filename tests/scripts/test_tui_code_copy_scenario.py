"""The copy scenario must distinguish transcript content from old history."""

import json
import re
import sqlite3
from contextlib import closing

import pytest

from scripts.tmux_feature_scenarios import DEFAULT_MANIFEST, _load_manifest


@pytest.fixture
def scenario():
    return _load_manifest(DEFAULT_MANIFEST)["features"]["next-code-block-indentation"]


CODE = 'def answer():\n    return "中文"\n\nprint(answer())\n'


@pytest.mark.parametrize(
    "transcript_code",
    [
        "",
        " " + CODE.replace("\n", "\n "),
        CODE.replace("\n\n", "\n"),
        CODE.replace("    return", "   return"),
        CODE.replace("def answer():", "print(answer())"),
        CODE.replace("中文", "changed"),
    ],
)
def test_previous_history_cannot_satisfy_transcript_code_assertions(scenario, transcript_code):
    turn = scenario["turns"][1]
    capture = (
        CODE
        + "code-copy-complete\n"
        + "Transcript · Esc/Ctrl+O to return\n"
        + "stored header\n"
        + transcript_code
        + "› COPY_DRAFT_中文\n"
    )
    assert all(value in capture for value in turn["expect_all"])
    assert not all(re.search(pattern, capture) for pattern in turn["expect_regex"])


def test_transcript_code_accepts_exact_source_after_its_heading(scenario):
    capture = (
        CODE
        + "Transcript · Esc/Ctrl+O to return\n"
        + "stored header\n"
        + CODE
        + "› COPY_DRAFT_中文\n"
    )
    assert all(re.search(pattern, capture) for pattern in scenario["turns"][1]["expect_regex"])


@pytest.mark.parametrize(
    ("messages", "accepted"),
    [
        ([], False),
        (["exact"], True),
        (["different"], False),
        (["exact", "exact"], False),
        (["exact", "different"], False),
        (["different", "exact"], False),
        (["extra-block"], False),
        (["plain-string"], False),
    ],
)
def test_stored_code_requires_one_whole_assistant_result(scenario, messages, accepted):
    assertion = scenario["post_assertions"][0]["sqlite_contains"]
    source = scenario["fake_openai"]["response"]
    with closing(sqlite3.connect(":memory:")) as database:
        database.execute("create table agent_messages (message_data text)")
        for kind in messages:
            content = [{"type": "output_text", "text": source if kind != "different" else "other"}]
            if kind == "extra-block":
                content.append({"type": "output_text", "text": "extra"})
            if kind == "plain-string":
                content = source
            database.execute(
                "insert into agent_messages values (?)",
                (json.dumps({"role": "assistant", "content": content}),),
            )
        actual = database.execute(assertion[1]).fetchone()[0]
    assert (actual == assertion[2]) is accepted
