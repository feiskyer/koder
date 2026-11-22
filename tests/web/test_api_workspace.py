"""``/api/workspace``: a project's files, kept inside the project directory."""

import os
import shutil
import stat
import subprocess
import sys

import pytest

from koder_agent.web.api import workspace

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360000002000001e221bc330000000049454e44ae426082"
)


def write(root, relative, content=""):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def git(cwd, *arguments):
    done = subprocess.run(["git", *arguments], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout


def init(project):
    git(project, "init", "-q", "-b", "main")
    git(project, "config", "user.name", "Test")
    git(project, "config", "user.email", "test@example.com")


def link(path, target):
    try:
        os.symlink(target, path)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")


@pytest.fixture
def outside(api):
    """A folder beside the project, with a file the project must never reach."""
    folder = api.project.parent / "outside"
    folder.mkdir()
    (folder / "secret.txt").write_text("outside the project\n")
    return folder


@pytest.fixture
def only_git(tmp_path, monkeypatch):
    """A PATH on which ``git`` is the only program."""
    folder = tmp_path / "bin"
    folder.mkdir()
    script = folder / "git"
    script.write_text(f'#!/bin/sh\nexec "{shutil.which("git")}" "$@"\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))


async def get(api, url, /, **query):
    response = await api.get(url, params={key: str(value) for key, value in query.items()})
    return response.status, await response.json()


# -- the command runner ------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_cuts_output_at_the_limit_and_stops_the_command(tmp_path):
    script = "import sys, time\nsys.stdout.write('x' * 200000)\nsys.stdout.flush()\ntime.sleep(60)"

    done = await workspace.run(sys.executable, "-c", script, cwd=str(tmp_path), limit=1000)

    assert done.truncated and done.code == 0 and done.stdout == b"x" * 1000


@pytest.mark.asyncio
async def test_run_reports_a_timeout_a_missing_program_and_feeds_stdin(tmp_path):
    slow = await workspace.run(
        sys.executable, "-c", "import time; time.sleep(60)", cwd=str(tmp_path), timeout=0.5
    )
    missing = await workspace.run("koder-no-such-program", cwd=str(tmp_path))
    echoed = await workspace.run(
        sys.executable,
        "-c",
        "import sys; sys.stdout.write(sys.stdin.read().upper()); sys.exit(3)",
        cwd=str(tmp_path),
        stdin=b"fed",
    )

    assert slow.code == 124 and "0.5 seconds" in slow.message
    assert missing.code == 127 and missing.stdout == b""
    assert (echoed.code, echoed.stdout) == (3, b"FED")


def test_messages_shown_to_the_user_never_carry_url_credentials():
    done = workspace.Completed(
        1, b"", b"fatal: unable to access 'https://alice:ghp_secret@github.com/a/b.git/'\n"
    )

    assert done.message == "fatal: unable to access 'https://***@github.com/a/b.git/'"
    assert workspace.redact("To ssh://git:hunter2@host/repo") == "To ssh://***@host/repo"
    assert workspace.redact("see https://example.com/a@b") == "see https://example.com/a@b"


# -- tree --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tree_lists_one_level_with_folders_first_and_names_in_order(api):
    write(api.project, "zeta.txt", "12345")
    write(api.project, "Alpha.md", "#")
    write(api.project, "beta.py", "")
    write(api.project, "src/deep/inner.py", "x")
    write(api.project, "Docs/readme.md", "x")
    write(api.project, ".git/config", "[core]")

    code, top = await get(api, "/api/workspace/tree")
    _, nested = await get(api, "/api/workspace/tree", path="src")

    assert code == 200 and top["path"] == "" and top["truncated"] is False
    assert [entry["name"] for entry in top["entries"]] == [
        "Docs",
        "src",
        "Alpha.md",
        "beta.py",
        "zeta.txt",
    ]
    assert top["entries"][0] == {
        "name": "Docs",
        "path": "Docs",
        "kind": "dir",
        "size": None,
        "ignored": False,
    }
    assert top["entries"][-1]["size"] == 5 and top["entries"][-1]["kind"] == "file"
    assert nested["entries"] == [
        {"name": "deep", "path": "src/deep", "kind": "dir", "size": None, "ignored": False}
    ]


@pytest.mark.asyncio
async def test_tree_marks_what_git_ignores_and_never_shows_the_repository_folder(api):
    init(api.project)
    write(api.project, ".gitignore", "node_modules/\n*.log\n")
    write(api.project, "node_modules/pkg/index.js", "x")
    write(api.project, "debug.log", "x")
    write(api.project, "app.py", "x")

    _, top = await get(api, "/api/workspace/tree")
    _, inner = await get(api, "/api/workspace/tree", path="node_modules")

    ignored = {entry["name"]: entry["ignored"] for entry in top["entries"]}
    assert ignored == {
        ".gitignore": False,
        "app.py": False,
        "debug.log": True,
        "node_modules": True,
    }
    assert [(entry["path"], entry["ignored"]) for entry in inner["entries"]] == [
        ("node_modules/pkg", True)
    ]


@pytest.mark.asyncio
async def test_tree_is_capped_and_says_so(api, monkeypatch):
    monkeypatch.setattr(workspace, "TREE_LIMIT", 3)
    for index in range(5):
        write(api.project, f"file-{index}.txt", "")

    _, listing = await get(api, "/api/workspace/tree")

    assert listing["truncated"] is True
    assert [entry["name"] for entry in listing["entries"]] == [
        "file-0.txt",
        "file-1.txt",
        "file-2.txt",
    ]


@pytest.mark.asyncio
async def test_tree_refuses_paths_that_leave_the_project(api, outside):
    write(api.project, "notes.txt", "x")
    link(api.project / "escape", outside)

    answers = {
        name: await get(api, "/api/workspace/tree", path=name)
        for name in ("..", "src/../..", str(outside), "escape", ".git", "missing", "notes.txt")
    }

    assert {name: code for name, (code, _) in answers.items()} == {
        "..": 400,
        "src/../..": 400,
        str(outside): 400,
        "escape": 400,
        ".git": 400,
        "missing": 404,
        "notes.txt": 400,
    }
    assert "leaves the project" in answers["escape"][1]["error"]
    assert "relative" in answers[str(outside)][1]["error"]


@pytest.mark.asyncio
async def test_tree_follows_a_link_that_stays_inside_the_project(api):
    write(api.project, "real/inner.txt", "x")
    link(api.project / "alias", api.project / "real")

    code, listing = await get(api, "/api/workspace/tree", path="alias")

    assert code == 200
    assert [entry["path"] for entry in listing["entries"]] == ["alias/inner.txt"]


@pytest.mark.asyncio
async def test_an_unknown_project_directory_is_refused(api):
    code, payload = await get(api, "/api/workspace/tree", cwd=str(api.project / "nowhere"))

    assert code == 400 and "Not a directory" in payload["error"]


# -- search ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_ranks_file_name_hits_before_scattered_ones(api):
    init(api.project)
    for name in (
        "koder_agent/web/server.py",
        "koder_agent/web/api/git.py",
        "koder_agent/server/notes.txt",
        "docs/overview.md",
        "tests/web/test_server.py",
        "s/e/r/v/e/r.txt",
    ):
        write(api.project, name, "x")

    code, found = await get(api, "/api/workspace/search", q="server")

    paths = [match["path"] for match in found["matches"]]
    assert code == 200 and found["truncated"] is False
    # The name's start first, then inside a name, then a folder's name, then scattered.
    assert paths == [
        "koder_agent/web/server.py",
        "tests/web/test_server.py",
        "koder_agent/server/notes.txt",
        "s/e/r/v/e/r.txt",
    ]
    assert found["matches"][0]["positions"] == list(range(16, 22))


@pytest.mark.asyncio
async def test_search_matches_a_subsequence_and_prefers_word_starts(api):
    for name in ("webui/src/views/SessionView.tsx", "webui/src/views/settings/voice.tsx"):
        write(api.project, name, "x")

    _, found = await get(api, "/api/workspace/search", q="sv")
    _, cased = await get(api, "/api/workspace/search", q="SV")
    _, none = await get(api, "/api/workspace/search", q="zzz")

    assert found["matches"][0]["path"] == "webui/src/views/SessionView.tsx"
    assert [found["matches"][0]["path"][at] for at in found["matches"][0]["positions"]] == [
        "S",
        "V",
    ]
    assert [match["path"] for match in cased["matches"]] == ["webui/src/views/SessionView.tsx"]
    assert none["matches"] == []


@pytest.mark.asyncio
async def test_search_lists_what_git_would_track_and_nothing_it_ignores(api):
    init(api.project)
    write(api.project, ".gitignore", "build/\n")
    write(api.project, "src/tracked_module.py", "x")
    write(api.project, "src/untracked_module.py", "x")
    write(api.project, "build/ignored_module.py", "x")
    git(api.project, "add", "src/tracked_module.py")
    write(api.project, "src/deleted_module.py", "x")
    git(api.project, "add", "src/deleted_module.py")
    (api.project / "src/deleted_module.py").unlink()

    _, found = await get(api, "/api/workspace/search", q="module")

    assert sorted(match["path"] for match in found["matches"]) == [
        "src/tracked_module.py",
        "src/untracked_module.py",
    ]


@pytest.mark.asyncio
async def test_search_without_a_repository_walks_and_skips_dependency_folders(api):
    for name in (
        "app/main_page.py",
        "node_modules/lib/main_page.js",
        ".venv/lib/main_page.py",
        "app/__pycache__/main_page.pyc",
        ".git/main_page",
    ):
        write(api.project, name, "x")

    _, found = await get(api, "/api/workspace/search", q="main_page")

    assert [match["path"] for match in found["matches"]] == ["app/main_page.py"]


@pytest.mark.asyncio
async def test_search_honours_the_limit_and_needs_a_query(api):
    for index in range(6):
        write(api.project, f"note-{index}.txt", "x")

    _, limited = await get(api, "/api/workspace/search", q="note", limit=2)
    _, capped = await get(api, "/api/workspace/search", q="note", limit=100000)
    empty = await get(api, "/api/workspace/search", q=" ")
    wrong = await get(api, "/api/workspace/search", q="note", limit="many")
    zero = await get(api, "/api/workspace/search", q="note", limit=0)

    assert len(limited["matches"]) == 2 and limited["truncated"] is True
    assert len(capped["matches"]) == 6 and capped["truncated"] is False
    assert [empty[0], wrong[0], zero[0]] == [400, 400, 400]


# -- grep --------------------------------------------------------------------------


def grep_fixture(project):
    write(project, "src/app.py", "import os\nNeedle = 1\nprint(needle.value)\n")
    write(project, "docs/guide.md", "a (needle) here\nplain line\n")
    write(project, "long.txt", "    " + "x" * 2000 + " needle " + "y" * 2000 + "\n")
    write(project, "data.bin", b"\x00\x01 needle \x00")
    write(project, ".git/needle.txt", "needle in the repository folder\n")


def by_place(matches):
    return {(match["path"], match["line"]): match for match in matches}


async def check_grep(api):
    """What both search tools must agree on."""
    grep_fixture(api.project)

    _, lower = await get(api, "/api/workspace/grep", q="needle")
    _, upper = await get(api, "/api/workspace/grep", q="Needle")
    _, literal = await get(api, "/api/workspace/grep", q="(needle)")
    _, dotted = await get(api, "/api/workspace/grep", q="needle.value")
    _, limited = await get(api, "/api/workspace/grep", q="needle", limit=2)

    places = by_place(lower["matches"])
    assert set(places) == {
        ("docs/guide.md", 1),
        ("long.txt", 1),
        ("src/app.py", 2),
        ("src/app.py", 3),
    }
    assert lower["truncated"] is False and "unavailable" not in lower
    # No capitals: any case matches. Capitals: the case must match.
    assert set(by_place(upper["matches"])) == {("src/app.py", 2)}
    # The query is a literal string, not a pattern.
    assert set(by_place(literal["matches"])) == {("docs/guide.md", 1)}
    assert set(by_place(dotted["matches"])) == {("src/app.py", 3)}
    # A match says where it is in the line it reports.
    line = places[("src/app.py", 3)]
    assert line["text"] == "print(needle.value)" and line["text"][line["start"] : line["end"]] == (
        "needle"
    )
    # A long line is clipped around its match.
    clipped = places[("long.txt", 1)]
    assert len(clipped["text"]) == workspace.LINE_CLIP
    assert clipped["text"].startswith("…x") and clipped["text"].endswith("…")
    assert clipped["text"][clipped["start"] : clipped["end"]] == "needle"
    assert len(limited["matches"]) == 2 and limited["truncated"] is True


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep is not installed")
async def test_grep_with_ripgrep(api):
    await check_grep(api)


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
async def test_grep_falls_back_to_git_where_there_is_no_repository(api, only_git):
    await check_grep(api)


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
async def test_grep_falls_back_to_git_inside_a_repository(api, only_git):
    init(api.project)
    write(api.project, ".gitignore", "build/\n")
    write(api.project, "build/out.txt", "needle in an ignored file\n")
    write(api.project, "tracked.txt", "needle one\n")
    write(api.project, "untracked.txt", "needle two\n")
    git(api.project, "add", "tracked.txt")

    _, found = await get(api, "/api/workspace/grep", q="needle")

    assert set(by_place(found["matches"])) == {("tracked.txt", 1), ("untracked.txt", 1)}


@pytest.mark.asyncio
async def test_grep_without_a_search_tool_is_an_empty_answer_not_an_error(
    api, tmp_path, monkeypatch
):
    write(api.project, "a.txt", "needle\n")
    empty = tmp_path / "no-tools"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    code, found = await get(api, "/api/workspace/grep", q="needle")

    assert code == 200
    assert found == {"query": "needle", "matches": [], "truncated": False, "unavailable": True}


@pytest.mark.asyncio
async def test_grep_refuses_an_empty_or_multi_line_query(api):
    empty = await get(api, "/api/workspace/grep", q="")
    lines = await get(api, "/api/workspace/grep", q="a\nb")
    long = await get(api, "/api/workspace/grep", q="x" * 600)

    assert [empty[0], lines[0], long[0]] == [400, 400, 400]


# -- reading a file ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_file_returns_text_with_its_facts(api):
    path = write(api.project, "src/app.py", "print('héllo')\n")

    code, payload = await get(api, "/api/workspace/file", path="src/app.py")

    assert code == 200
    assert payload == {
        "path": "src/app.py",
        "kind": "text",
        "language": "python",
        "size": path.stat().st_size,
        "mtime": path.stat().st_mtime,
        "truncated": False,
        "text": "print('héllo')\n",
    }


@pytest.mark.asyncio
async def test_file_names_the_language_from_the_file_name(api):
    names = {
        "a.tsx": "typescript",
        "b.MD": "markdown",
        "Makefile": "makefile",
        "c.toml": "ini",
        "d.unknown": "",
        "c": "",
        ".bashrc": "",
    }
    for name in names:
        write(api.project, name, "x")

    found = {}
    for name in names:
        found[name] = (await get(api, "/api/workspace/file", path=name))[1]["language"]

    assert found == names


@pytest.mark.asyncio
async def test_file_truncates_long_text_without_splitting_a_character(api, monkeypatch):
    monkeypatch.setattr(workspace, "TEXT_LIMIT", 10)
    write(api.project, "long.txt", "abcdefghi" + "é" * 20)
    write(api.project, "short.txt", "0123456789")

    _, long = await get(api, "/api/workspace/file", path="long.txt")
    _, short = await get(api, "/api/workspace/file", path="short.txt")

    assert long["kind"] == "text" and long["truncated"] is True and long["text"] == "abcdefghi"
    assert long["size"] == 49
    assert short["truncated"] is False and short["text"] == "0123456789"


@pytest.mark.asyncio
async def test_file_tells_binary_from_text_by_its_bytes(api):
    write(api.project, "blob.dat", b"abc\x00def")
    write(api.project, "latin.txt", "café".encode("latin-1"))
    write(api.project, "empty.txt", b"")

    _, blob = await get(api, "/api/workspace/file", path="blob.dat")
    _, latin = await get(api, "/api/workspace/file", path="latin.txt")
    _, empty = await get(api, "/api/workspace/file", path="empty.txt")

    assert blob["kind"] == "binary" and "text" not in blob and blob["size"] == 7
    assert latin["kind"] == "binary" and "text" not in latin
    assert empty["kind"] == "text" and empty["text"] == ""


@pytest.mark.asyncio
async def test_file_names_images_and_pdfs_and_gives_an_svg_its_source(api):
    write(api.project, "pixel.png", PNG)
    write(api.project, "paper.PDF", b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    write(api.project, "icon.svg", "<svg xmlns='http://www.w3.org/2000/svg'/>")

    _, image = await get(api, "/api/workspace/file", path="pixel.png")
    _, paper = await get(api, "/api/workspace/file", path="paper.PDF")
    _, icon = await get(api, "/api/workspace/file", path="icon.svg")

    assert image["kind"] == "image" and "text" not in image and image["size"] == len(PNG)
    assert paper["kind"] == "pdf" and "text" not in paper
    assert icon["kind"] == "image" and icon["text"].startswith("<svg") and icon["language"] == "xml"


@pytest.mark.asyncio
async def test_file_refuses_folders_missing_files_and_paths_outside_the_project(api, outside):
    write(api.project, "src/app.py", "x")
    write(api.project, ".git/config", "[remote]\nurl = https://user:token@example.com/x.git\n")
    link(api.project / "leak.txt", outside / "secret.txt")
    link(api.project / "inside.py", api.project / "src" / "app.py")

    answers = {
        name: await get(api, "/api/workspace/file", path=name)
        for name in (
            "src",
            "",
            "nope.txt",
            "src/app.py/child",
            "../outside/secret.txt",
            str(outside / "secret.txt"),
            "leak.txt",
            ".git/config",
            ".GIT/config",
            "inside.py",
        )
    }
    no_path = await api.get("/api/workspace/file")

    assert {name: code for name, (code, _) in answers.items()} == {
        "src": 400,
        "": 400,
        "nope.txt": 404,
        "src/app.py/child": 404,
        "../outside/secret.txt": 400,
        str(outside / "secret.txt"): 400,
        "leak.txt": 400,
        ".git/config": 400,
        ".GIT/config": 400,
        "inside.py": 200,
    }
    assert answers["inside.py"][1]["text"] == "x"
    assert "token" not in str(answers[".git/config"][1])
    assert "outside the project" not in str(answers["leak.txt"][1])
    assert no_path.status == 400


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
async def test_file_never_opens_something_that_is_not_a_file(api):
    os.mkfifo(api.project / "pipe")

    code, payload = await get(api, "/api/workspace/file", path="pipe")

    assert code == 400 and "not a regular file" in payload["error"]


# -- raw bytes ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_raw_serves_images_and_pdfs_inline_with_a_fixed_type(api):
    write(api.project, "art/pixel.png", PNG)
    write(api.project, "résumé.pdf", b"%PDF-1.4\n")

    image = await api.get("/api/workspace/raw", params={"path": "art/pixel.png"})
    paper = await api.get("/api/workspace/raw", params={"path": "résumé.pdf"})

    assert image.status == 200 and await image.read() == PNG
    assert image.headers["Content-Type"] == "image/png"
    assert image.headers["Content-Disposition"] == "inline; filename*=UTF-8''pixel.png"
    assert image.headers["X-Content-Type-Options"] == "nosniff"
    assert paper.headers["Content-Type"] == "application/pdf"
    assert paper.headers["Content-Disposition"] == "inline; filename*=UTF-8''r%C3%A9sum%C3%A9.pdf"


@pytest.mark.asyncio
async def test_raw_gives_an_svg_as_an_image_only_to_an_img_element(api):
    source = "<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>"
    write(api.project, "icon.svg", source)

    opened = await api.get("/api/workspace/raw", params={"path": "icon.svg"})
    embedded = await api.get(
        "/api/workspace/raw", params={"path": "icon.svg"}, headers={"Sec-Fetch-Dest": "image"}
    )

    assert opened.headers["Content-Type"] == "text/plain; charset=utf-8"
    assert embedded.headers["Content-Type"] == "image/svg+xml"
    for response in (opened, embedded):
        assert response.headers["Content-Security-Policy"] == "sandbox"
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert await response.text() == source


@pytest.mark.asyncio
async def test_raw_refuses_other_types_large_files_and_paths_outside(api, outside, monkeypatch):
    write(api.project, "page.html", "<script>alert(1)</script>")
    write(api.project, "notes.txt", "x")
    write(api.project, "big.png", PNG)
    write(api.project, "folder.png/inner.txt", "x")
    write(outside, "photo.png", PNG)
    link(api.project / "photo.png", outside / "photo.png")
    link(api.project / "disguised.png", api.project / "notes.txt")
    monkeypatch.setattr(workspace, "RAW_LIMIT", len(PNG) - 1)

    codes = {}
    for name in (
        "page.html",
        "notes.txt",
        "big.png",
        "folder.png",
        "missing.png",
        "../outside/photo.png",
        "photo.png",
        "disguised.png",
    ):
        codes[name] = (await api.get("/api/workspace/raw", params={"path": name})).status

    assert codes == {
        "page.html": 415,
        "notes.txt": 415,
        "big.png": 413,
        "folder.png": 400,
        "missing.png": 404,
        "../outside/photo.png": 400,
        "photo.png": 400,
        "disguised.png": 415,
    }


# -- saving ------------------------------------------------------------------------


async def put(api, **body):
    response = await api.put("/api/workspace/file", json=body)
    return response.status, await response.json()


@pytest.mark.asyncio
async def test_put_replaces_a_file_and_keeps_its_mode(api):
    path = write(api.project, "run.sh", "#!/bin/sh\necho old\n")
    path.chmod(0o755)
    _, opened = await get(api, "/api/workspace/file", path="run.sh")

    code, saved = await put(
        api, path="run.sh", text="#!/bin/sh\necho new\n", expected_mtime=opened["mtime"]
    )

    assert code == 200
    assert path.read_text() == "#!/bin/sh\necho new\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o755
    assert saved == {"path": "run.sh", "size": path.stat().st_size, "mtime": path.stat().st_mtime}
    assert sorted(entry.name for entry in api.project.iterdir()) == ["run.sh"]


@pytest.mark.asyncio
async def test_put_writes_the_text_byte_for_byte(api):
    text = "first\r\nsecond\r\n\ufeffthird — 完\n"

    code, _ = await put(api, path="windows.txt", text=text)

    assert code == 200
    assert (api.project / "windows.txt").read_bytes() == text.encode("utf-8")


@pytest.mark.asyncio
async def test_put_refuses_a_file_that_changed_since_it_was_opened(api):
    path = write(api.project, "notes.md", "one\n")
    _, opened = await get(api, "/api/workspace/file", path="notes.md")
    path.write_text("changed elsewhere\n")
    os.utime(path, (opened["mtime"] + 5, opened["mtime"] + 5))

    code, refused = await put(api, path="notes.md", text="mine\n", expected_mtime=opened["mtime"])
    _, reopened = await get(api, "/api/workspace/file", path="notes.md")
    again, _ = await put(api, path="notes.md", text="mine\n", expected_mtime=reopened["mtime"])

    assert code == 409 and "changed on disk" in refused["error"]
    assert again == 200 and path.read_text() == "mine\n"


@pytest.mark.asyncio
async def test_put_refuses_to_recreate_a_file_that_was_deleted_meanwhile(api):
    path = write(api.project, "gone.txt", "x")
    _, opened = await get(api, "/api/workspace/file", path="gone.txt")
    path.unlink()

    code, refused = await put(api, path="gone.txt", text="y", expected_mtime=opened["mtime"])

    assert code == 409 and "deleted" in refused["error"] and not path.exists()


@pytest.mark.asyncio
async def test_put_creates_a_file_and_its_folders_only_when_asked(api):
    write(api.project, "src/app.py", "x")

    beside, _ = await put(api, path="src/new.py", text="new\n")
    refused, why = await put(api, path="pkg/deep/mod.py", text="deep\n")
    created, _ = await put(api, path="pkg/deep/mod.py", text="deep\n", create=True)
    blocked, _ = await put(api, path="src/app.py/child.py", text="x", create=True)

    assert beside == 200 and (api.project / "src/new.py").read_text() == "new\n"
    assert refused == 400 and "create" in why["error"]
    assert created == 200 and (api.project / "pkg/deep/mod.py").read_text() == "deep\n"
    assert blocked == 400 and (api.project / "src/app.py").read_text() == "x"


@pytest.mark.asyncio
async def test_put_refuses_paths_outside_the_project_and_bad_bodies(api, outside):
    write(api.project, "src/app.py", "x")
    link(api.project / "leak.txt", outside / "secret.txt")
    link(api.project / "elsewhere", outside)

    codes = {
        "parent": (await put(api, path="../outside/new.txt", text="x"))[0],
        "absolute": (await put(api, path=str(outside / "new.txt"), text="x"))[0],
        "through a file link": (await put(api, path="leak.txt", text="x"))[0],
        "through a folder link": (await put(api, path="elsewhere/new.txt", text="x"))[0],
        "repository data": (await put(api, path=".git/hooks/pre-commit", text="x", create=True))[0],
        "a folder": (await put(api, path="src", text="x"))[0],
        "the project itself": (await put(api, path="", text="x"))[0],
        "no text": (await put(api, path="src/app.py"))[0],
        "text that is not a string": (await put(api, path="src/app.py", text=["x"]))[0],
        "a time that is not a number": (
            await put(api, path="src/app.py", text="x", expected_mtime="now")
        )[0],
        "no path": (await put(api, text="x"))[0],
    }

    assert set(codes.values()) == {400}, codes
    assert (outside / "secret.txt").read_text() == "outside the project\n"
    assert sorted(entry.name for entry in outside.iterdir()) == ["secret.txt"]
    assert not (api.project / ".git").exists()


@pytest.mark.asyncio
async def test_put_through_a_link_inside_the_project_keeps_the_link(api):
    target = write(api.project, "config/real.toml", "a = 1\n")
    link(api.project / "current.toml", target)

    code, _ = await put(api, path="current.toml", text="a = 2\n")

    assert code == 200
    assert (api.project / "current.toml").is_symlink() and target.read_text() == "a = 2\n"


@pytest.mark.asyncio
async def test_put_refuses_text_larger_than_the_limit(api, monkeypatch):
    monkeypatch.setattr(workspace, "WRITE_LIMIT", 8)

    code, refused = await put(api, path="big.txt", text="123456789")

    assert code == 413 and "larger" in refused["error"] and not (api.project / "big.txt").exists()
