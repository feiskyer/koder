# Run: playbooks by project type

Pick the section matching the type detected from the manifests. If nothing
fits, start from the closest one and adapt.

## CLI tool

- Find the real entry point: `[project.scripts]` in pyproject.toml, `bin` in
  package.json, or the built binary path.
- Run it through its runner so you exercise the installed surface:
  `uv run <cli>`, `npx <cli>`, `./target/release/<cli>`, rather than
  `python -m` on an arbitrary module.
- Drive it with a small realistic invocation that produces output. `--help`
  proves the entry point resolves; a real subcommand with real input proves the
  app works.
- Capture stdout, stderr, and the exit code. A meaningful exit code (a linter
  returning 1 on findings) is part of the observation.

## Server / API

- Start it in the background with `run_shell` and `run_in_background=true`; a
  foreground server blocks the shell.
- Poll `shell_output` until the listening line appears ("Listening on",
  "Uvicorn running", the port number) instead of sleeping a fixed time.
- Exercise a real endpoint with `curl`: a health route first, then the route
  relevant to the task. Read the response body, not just the status code.
- Prefer an unused port (`PORT=...`) if the default might collide. Terminate
  the process with `shell_kill` when done.

## TUI / interactive terminal app

- `run_shell` does not support direct stdin interactivity: the app takes over
  the terminal and the session hangs.
- For a smoke run, wrap it in a pty with a piped quit keystroke or a timeout to
  see startup output and confirm it boots. `script` syntax differs by OS:
  macOS/BSD `script -q /dev/null <cmd>`; Linux (util-linux)
  `script -qc "<cmd>" /dev/null`.
- If the task needs real interaction (navigating menus, toggling options) and
  no pty-driving tooling exists here, state that limitation and report what the
  smoke run showed. A boot log does not show that the UI works.

## Web frontend

- Start the dev server in the background (`run_shell` with
  `run_in_background=true`) and poll `shell_output` for the ready/compiled
  line.
- `curl` the page URL to confirm it serves: check the HTTP status and that the
  body contains expected markup (a title, a root element, mounted content). The
  first request may be slow while routes compile on demand.
- Visual verification needs a browser. Without browser tooling, say so: "the
  page serves and returns expected HTML; visual rendering was not verified." An
  HTML string does not show how the page looks.
- Kill the dev server with `shell_kill` when done.

## Library / SDK

- There is no app to run. Build the smallest real consumer: a scratch script in
  a temp dir that imports the installed package the way a user would (the
  public package name, not `./src/...` internals) and calls its primary public
  API with realistic input.
- Run it and capture the output. Label the result as a consumer demo of the
  public surface, not app verification.

## docker-compose / Procfile

These usually reduce to the server playbook, with `docker compose up -d` or the
Procfile command as the launch line.
