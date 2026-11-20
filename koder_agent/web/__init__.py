"""Koder Web: a browser surface over the same runtime the terminal UI drives.

``koder web`` starts a local gateway (``server``) that serves the browser
client and supervises one session worker process per live session
(``supervisor``). A worker (``worker``) runs the ordinary harness session flow
with a frontend that speaks a line-delimited JSON protocol (``protocol``)
instead of drawing a terminal.
"""
