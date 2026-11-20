---
version: 1
slug: "webui"
primary_target: "webui"
related_targets: []
---

# Koder Web workbench

Scope: the whole browser client (`webui/`), an Operate surface. Audience: developers supervising Koder sessions on their own machine; the job is to read what the agent did, decide, and steer. Constraints: English and Simplified Chinese copy, light and dark themes, keyboard-complete, loopback by default.

## Direction contract

THESIS: The agent proposes; the developer seals. Approval is the one act only the human performs, so it is the one thing the interface marks in colour. It refuses the category default of a grey chat column with a blue or violet accent and rounded bubbles.

OWN-WORLD: Seal, ink and paper. Near-neutral paper ground, soft-black ink, hairline rules, square corners. One cinnabar red, used only for the seal: the mark, the primary action, a pending decision. Ochre gold marks live work and time. No green, blue or violet anywhere; diffs read as gold wash for added and cinnabar wash for removed. System sans for prose, one mono for code and figures.

STORY: The developer sees at a glance which session needs them, reads the actual command or diff, and answers with one key. Every answer stays in the transcript as a small square seal beside the step it decided.

FIRST VIEWPORT: Left, a paper sidebar of sessions grouped by project with state marks. Centre, the transcript: numbered steps, tool results as ruled plates, a per-turn account line. Bottom, the composer; a pending approval takes its seat with the command, the four answers and an empty dashed seal frame. Right, an inspector for plan, changes and agents. A status line carries context, tokens, cost, branch.

FORM: A working product shell with one signature move, the seal press on a decision. seed: none (pinned) — "不要绿色/蓝色这些AI配色，要选择你心中认为最美最优雅的，只要最好的，其他有瑕疵没特色没设计感老套的都不要".

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.
