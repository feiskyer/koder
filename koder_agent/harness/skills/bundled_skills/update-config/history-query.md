# Counting run_shell commands from session history

History lives in SQLite at `~/.koder/koder.db`, table
`agent_messages(session_id, message_data, created_at)`; `message_data` is JSON.
Tool calls look like
`{"type": "function_call", "name": "<tool>", "arguments": "<json-string>"}`,
and for `run_shell` the arguments JSON contains a `"command"` field.

Run a read-only query (note `mode=ro`) via run_shell, for example:

```bash
python3 -c "
import json, re, sqlite3, collections, os
db = os.path.expanduser('~/.koder/koder.db')
conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
rows = conn.execute(\"SELECT message_data FROM agent_messages WHERE message_data LIKE '%function_call%'\")
shell = collections.Counter()
WRAPPERS = {'sudo','timeout','env','nohup','nice','command'}
for (raw,) in rows:
    try: m = json.loads(raw)
    except Exception: continue
    if m.get('type') != 'function_call' or m.get('name') != 'run_shell': continue
    try: cmd = json.loads(m.get('arguments') or '{}').get('command','')
    except Exception: continue
    for part in re.split(r'&&|\|\||;|\|', cmd):
        toks = part.strip().split()
        while toks and (toks[0] in WRAPPERS or '=' in toks[0]): toks.pop(0)
        if toks:
            sub = toks[1] if len(toks) > 1 and re.fullmatch(r'[a-z][a-z0-9-]*', toks[1]) else ''
            shell[(toks[0] + (' ' + sub if sub else ''))] += 1
for k, v in shell.most_common(30): print(v, k)
"
```

Token handling: strip wrapper prefixes (`sudo`, `timeout`, `env VAR=x ...`),
split compound commands on `&&`, `;`, `|`, and count each part's leading
command plus first subcommand. Discard junk tokens that are obviously heredoc
or script content rather than commands.

This normalization is only a frequency estimate, not a permission decision.
Inspect the original full commands, executable paths, wrappers, and flags
before proposing rules; a normalized name is not evidence that a command is safe.
