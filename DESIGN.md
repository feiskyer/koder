---
name: Koder Web
description: Seal, ink and paper. The agent proposes; the developer seals.
colors:
  paper: "#fcfbf9"
  paper-2: "#f5f2ed"
  paper-3: "#ebe6de"
  rule: "#e6e1d8"
  rule-strong: "#cfc8bc"
  ink: "#1a1816"
  ink-2: "#544f49"
  ink-3: "#746e66"
  cinnabar: "#c9301a"
  cinnabar-ink: "#b02a17"
  cinnabar-wash: "#fbeae5"
  on-cinnabar: "#fffdfb"
  gold: "#8a6212"
  gold-fill: "#b8862b"
  gold-wash: "#f8efd9"
  add-wash: "#f6ecd0"
  del-wash: "#fbe3dd"
  lacquer-paper: "#171412"
  lacquer-paper-2: "#1f1b18"
  lacquer-rule-strong: "#463e37"
  lacquer-ink: "#efe9e0"
  lacquer-ink-2: "#b8b0a4"
  lacquer-cinnabar: "#e2513a"
  lacquer-on-cinnabar: "#1a1412"
  lacquer-gold: "#dcb05e"
typography:
  title:
    fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', 'Helvetica Neue', Arial, sans-serif"
    fontSize: "1.5rem"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.015em"
  message:
    fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', 'Helvetica Neue', Arial, sans-serif"
    fontSize: "1rem"
    fontWeight: 600
    lineHeight: 1.45
  body:
    fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', 'Helvetica Neue', Arial, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.62
  label:
    fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', 'Helvetica Neue', Arial, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.5
  mono:
    fontFamily: "'Commit Mono', 'SF Mono', ui-monospace, Menlo, Consolas, monospace"
    fontSize: "0.71875rem"
    fontWeight: 400
    lineHeight: 1.6
rounded:
  hairline: "4px"
  control: "8px"
  surface: "12px"
  hero: "16px"
spacing:
  "1": "4px"
  "2": "8px"
  "3": "12px"
  "4": "16px"
  "5": "24px"
  "6": "32px"
  "7": "48px"
components:
  button-primary:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.control}"
    padding: "0 12px"
    height: "32px"
  button-send:
    backgroundColor: "{colors.cinnabar}"
    textColor: "{colors.on-cinnabar}"
    typography: "{typography.label}"
    rounded: "{rounded.control}"
    padding: "0 12px"
    height: "32px"
  button-send-hover:
    backgroundColor: "{colors.cinnabar-ink}"
  button-quiet:
    textColor: "{colors.ink-2}"
    rounded: "{rounded.control}"
    padding: "0 12px"
    height: "32px"
  chip:
    textColor: "{colors.ink-2}"
    rounded: "{rounded.control}"
    padding: "0 8px"
    height: "24px"
  plate:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink-2}"
    typography: "{typography.mono}"
    rounded: "{rounded.control}"
  plate-caption:
    backgroundColor: "{colors.paper-2}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    padding: "6px 10px"
  request-card:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.surface}"
    padding: "14px 16px"
  composer:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.hero}"
  session-row-current:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.control}"
    padding: "7px 8px"
---

# Koder Web

## Overview

Koder Web is a workbench for supervising a coding agent: read what it did,
decide, steer. The design follows from one idea. The agent proposes; the
developer seals. Approving is the one act only the person performs, so it is the
one thing the interface marks in colour.

The world is seal, ink and paper. A near-neutral paper ground, soft-black ink for
text and hairlines, square corners, one cinnabar red. The brand mark is a small
square seal with a K cut into it, the K made of a cursor bar and a chevron. A
pending decision shows an empty dashed seal frame; answering presses the seal,
and the decision stays in the transcript under its mark. Ochre gold marks work
in progress and time. There is no green, blue or violet anywhere, including
diffs and syntax colour.

The source of truth for every value is `webui/src/styles/tokens.css`. The light
theme is called Paper and the dark theme Lacquer; both come from the same token
names, so a component never names a colour directly.

## Colors

### Primary

- **Cinnabar** (`cinnabar` #c9301a, Lacquer #e2513a). The person's own acts: the
  seal mark, the send button, a pending approval's border and empty seal, the
  small square before each message the person sent, "needs you" in the session
  list. `cinnabar-ink` (#b02a17) is the text-weight version, also used for
  failures, which are told apart from decisions by words and shape.

### Secondary

- **Ochre gold** (`gold` #8a6212 as text, `gold-fill` #b8862b as fill). Work in
  progress and time: the running mark, the streaming caret, the context meter,
  "waiting for approval", the current plan step.

### Neutral

- **Paper** (`paper`, `paper-2`, `paper-3`). The page, panels and captions, and
  hover or selected fills. Not cream: the tint is barely warm.
- **Ink** (`ink`, `ink-2`, `ink-3`). Text in three weights of emphasis. `ink-3`
  is the lightest text allowed; it holds 4.5:1 on `paper` and `paper-2`.
- **Rule** (`rule`, `rule-strong`). One-pixel lines. `rule-strong` edges
  controls; `rule` separates content.

### Named Rules

- **Ink is drawn, never flooded.** Ink is for text and lines. No surface, button
  or badge is filled with ink. The main button is paper with a ruled edge.
- **One red, one meaning.** Cinnabar never decorates. If an element is red, the
  person did it, must do it, or something failed.
- **Diffs without green.** Added lines carry a gold wash (`add-wash`) and a `+`;
  removed lines a cinnabar wash (`del-wash`) and a `−`. The sign and the line
  numbers carry the meaning, the wash supports it.
- **The seal's glyph is the ground.** Text on cinnabar uses `on-cinnabar`, which
  is the paper colour in each theme, so the K reads as cut out of the seal.
- **Agents keep their colour.** Sub-agents take one of five warm hues
  (`--agent-1` to `--agent-5`) by position and keep it everywhere they appear.

## Typography

Two families. The system sans sets everything a person or the model wrote, and
keeps Latin and Chinese at the same weight and height without a web-font
download. Commit Mono sets everything the machine produced or will run:
commands, paths, output, diffs, counts and times.

### Hierarchy

| Role | Size | Weight | Use |
|---|---|---|---|
| Title | 1.5rem | 600 | The start page question only. |
| Message | 1rem | 600 | What the person sent; request headings. |
| Body | 0.875rem / 1.62 | 400 | Model prose, capped at 72ch. |
| Label | 0.8125rem | 400 to 600 | Controls, lists, captions. |
| Small | 0.75rem, 0.6875rem | 400 | Hints, times, counts. |
| Mono | 0.71875rem / 1.6 | 400 | Machine text. |

The scale is fixed in rem with a ratio near 1.15. Numbers that change or align
use tabular figures. Chinese text is never set in italics.

### Named Rules

- **Mono means machine.** If a string could be pasted into a shell or a file, it
  is mono. Interface labels are never mono.
- **Weight before size.** Hierarchy inside a panel comes from weight (400, 600)
  and ink level, not from more sizes.

## Layout

Three columns on a wide screen: the session list (`268px`), the active view
(Welcome, Session, Inbox, Automations, or 23-section Settings), and an optional
resizable side panel (`340px` default, wider for code/diff/terminal/browser
workbenches). The session column holds a `52px` header, the transcript, the dock
(queue, a pending request card, and the unified composer), and a minimal `26px`
status line. Transcript and dock share one centred column of at most `880px`.

Spacing uses the 4px scale. Related rows sit 4 to 8px apart, blocks in the
transcript 12px, a new message from the person gets extra space above it, panel
sections 16px of padding.

Below 1100px the side panel overlays the session; below 860px the session list
becomes a drawer opened from the header. On a coarse pointer, controls grow to
40px. The smallest supported width is 390px.

## Elevation & Depth

The page stays quiet and editorial. Primary separation comes from a one-pixel
rule and a step of paper tone (`paper` / `paper-2` / `paper-3`). Three soft
warm-ink elevation tokens govern subtle lift without heaviness: `--shadow-sm`
for active pills/cards on `paper-2`, `--shadow` for menus, completion popups,
floating quote/latest pills and drawers, and `--shadow-lg` for modal dialogs and
the command palette (whose backdrop uses `--backdrop` with a light `4px` blur).
The composer uses dedicated `--composer-shadow` / `--composer-shadow-focus`
tokens.

### Named Rules

- **A line or a tone, not both.** Surfaces separate by a rule or by a step of
  paper tone; shadows are kept warm and restrained.
- **No gradients.** No fill uses a colour gradient; colour stays flat paper,
  ink, cinnabar and ochre gold.

## Shapes

All geometry follows the four-step radius scale defined in `tokens.css`:
`--radius-1` (`4px`) for hairlines, badges, segmented items and keyboard caps;
`--radius-2` (`8px`) for buttons, inputs, menu rows, tabs and plates;
`--radius-3` (`12px`) for cards, request cards and floating menus; and
`--radius-4` (`16px`) for the composer hero surface and modal dialogs. Capsule
radii (`999px`) are reserved for toggles, circular send/stop controls and status
dots. The seal mark and decision impressions remain square. Icons are Lucide at
one stroke weight (`1.75`), 13 to 17px; there are no emoji.

## Components

### Buttons

- **Primary** (`.btn-primary`): paper fill, `rule-strong` edge, ink text at 600.
  The edge turns ink on hover. Disabled: `paper-2`, `ink-3`.
- **Send** (in the composer): cinnabar fill, `on-cinnabar` text. The only filled
  button.
- **Quiet** (`.btn-quiet`): text only; `paper-3` fill on hover or when it names
  the current page.
- **Icon** (`.icon-btn`): 30px square, `paper-3` on hover, always with an
  accessible name and a title.

### Composer & Pickers

The composer (and Welcome prompt card) is a `16px`-radius paper surface with a
single bottom control row: on the left, `+` (attach images/files, `@` mention,
`/` command, prompt templates), borderless model/effort/permission pickers, and
plan-mode toggle; on the right, a circular context-usage ring, voice dictation
control, and a circular cinnabar send/stop button. A line starting with `!`
switches the textarea to mono. `@` (files, agents, MCP resources, `@session:`)
and `/` (commands, skills, MCP prompts) share the same CLI-backed completion
popup above the composer.

### Side panel & Workbenches

The side panel groups workspace tools into pill tabs: `Plan` (plan steps +
trajectory/timing ledger), `Review` (git changes with Working Tree / Staged /
Branch / Last turn scopes, staging, commit & PR drafts with AI generation),
`Files` (tree + line-jumpable viewer), `Agents` (Subagents live transcript &
follow-up, Background Tasks stream & stop, Team roster & task board), `Terminal`
(PTY), and `Browser` (embedded preview).

### Inbox, Automations & Settings

- **Inbox (`/inbox`)**: Chronological activity stream aggregating waiting
  approvals, running sessions, unread replies, and automation runs, linked from
  the sidebar with a live attention badge.
- **Automations (`/automations`)**: Scheduled job list, run logs, and template
  starters.
- **Settings (`/settings/*`)**: 23 grouped sections covering all CLI
  `config.yaml` / `settings.json` fields, MCP OAuth forms, manual OAuth
  code-paste sign-in, in-memory passphrase Vault unlock/lock, and the CLI
  console fallback.

### Plates

A tool result is a plate: a ruled box with a caption row (`paper-2`) and the
machine's text below. The caption reads verb, subject, then facts at the right
(lines changed, exit code, state, duration). Look-ups fold into one "Explored"
plate with a row per call. A delegating call and its agents are one plate with a
row per agent. Long output folds after 14 lines.

### Navigation

The session list groups sessions by project. A row shows a state mark, the
title, the time, and what is happening when something is. The current row is a
ruled paper card with a left cinnabar seal bar. A session that needs a decision
shows the empty seal frame and "Needs you" in cinnabar.

### The seal

- **Mark**: cinnabar square, K cut out. The K is two terminal glyphs, a cursor
  bar and a chevron, with a cut between them. Brand, favicon.
- **Logotype**: the mark as the initial, then `oder` in Commit Mono Bold, in
  ink. The name is also the command, so it is set in mono. Sidebar, README.
- **Empty frame**: dashed cinnabar square. A decision is pending.
- **Impressions**: allow (check), this session, always, deny (cross, in ink).
  One line in the transcript records each decision under its impression.
- **Press**: answering scales the seal in over 170ms. It is the interface's one
  authored motion; everything else is a 130 to 200ms state change.

The seal is drawn on a 27-unit square with a corner radius of 2. The K is 19
high: a bar 3.5 wide, a cut of 1.2, then a chevron whose arms rise at about 48
degrees and end 4.7 wide, cut level with the bar. It sits 0.3 right of centre,
where it looks centred. In the client the mark is `webui/src/ui/Seal.tsx`, the
logotype `webui/src/ui/Logo.tsx` and the favicon `webui/public/seal.svg`. The
files for use anywhere else are in `docs/assets/`: `koder-mark.svg`, and
`koder-logo.svg` for a light ground with `koder-logo-dark.svg` for a dark one.

### The request card

A pending approval, user question, MCP elicitation, secret prompt, or Markdown
plan review takes the composer's seat: a cinnabar-edged `12px`-radius card with
the action, reason, exact command or diff, and keyboard-reachable answers. Plan
review splits the Markdown plan into annotatable sections with inline comment
chips and a one-click revision submission. The highlighted answer has a cinnabar
wash; "no" highlights in ink. The card is bounded in height so the transcript
stays readable.

### The turn account

Each turn ends with one mono line: outcome, elapsed time, tool count, tokens and
cost, followed by a hairline to the column edge.

## Do's and Don'ts

### Do:

- Take every colour, radius and space from a token; add a token before adding a
  value.
- Keep cinnabar for the person's acts, pending decisions and failures.
- Set commands, paths, output and figures in mono with tabular numbers.
- State status in words as well as colour.
- Give an empty panel one sentence that says what will appear there.
- Send the terminal's own command from a control, so a change shows in the
  transcript and has one code path.

### Don't:

- Fill a surface or button with ink.
- Use green, blue or violet, including for links, success, diffs or syntax.
- Add gradients, coloured side stripes on cards, or heavy shadows on flat
  inline containers.
- Nest a bordered box inside a bordered box to group content; use a rule.
- Use an emoji or a second icon style.
- Put uppercase tracked labels above headings.
- Animate layout, or add motion beyond a short state change and the seal press.
