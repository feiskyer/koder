---
name: loop
description: Translate a recurring or scheduled prompt into the /loop runtime command. Use when the user wants a prompt or slash command to run on an interval or cron schedule.
argument_hint: "[interval] <prompt>"
disable_model_invocation: true
---

Scheduled prompts are managed by the `/loop` runtime command, not by this skill. Your job is to
turn the schedule the user described in $ARGUMENTS into the exact `/loop` command and show it to
them to run. Don't execute the prompt yourself.

Supported forms:

- `/loop @every 5m <prompt>`: run every 5 minutes (`m`, `h`, `d` units)
- `/loop 5m <prompt>`: same, without the `@every` word
- `/loop @every:300 <prompt>`: seconds form, valid only when it aligns to whole minutes
- `/loop 0 9 * * * <prompt>`: 5-field cron schedule, local time
- `/loop once 30 14 * * 1 <prompt>`: one-shot run at the next matching time
- `/loop list` (or `ls`): list scheduled jobs
- `/loop delete <id>` (or `remove`, `rm`): delete a job

`/loop` stores every schedule as a 5-field cron expression, so it rejects `@after-turn`,
sub-minute intervals, and intervals cron can't represent evenly (for example `45m`). For those,
suggest the nearest representable schedule or an explicit cron expression, and say why.

Jobs are stored in `~/.koder/scheduled_tasks.json` by default and fire only while Koder is
running.
