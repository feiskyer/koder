---
name: Koder Web
description: Seal, ink and paper. The agent proposes; the developer seals.
colors:
  paper: "#fcfbf9"
  paper-2: "#f5f3ef"
  paper-3: "#ece9e3"
  rule: "#e2ded6"
  rule-strong: "#cdc7bc"
  ink: "#1a1816"
  ink-2: "#57534d"
  ink-3: "#6f6a63"
  cinnabar: "#c9301a"
  cinnabar-ink: "#b02a17"
  cinnabar-wash: "#fbe9e4"
  on-cinnabar: "#fffdfb"
  gold: "#8a6212"
  gold-fill: "#b8862b"
  add-wash: "#f6ecd0"
  del-wash: "#fbe3dd"
  lacquer-paper: "#181513"
  lacquer-paper-2: "#1f1b18"
  lacquer-rule-strong: "#453d36"
  lacquer-ink: "#ede7dd"
  lacquer-ink-2: "#b5ada1"
  lacquer-cinnabar: "#e2513a"
  lacquer-on-cinnabar: "#1a1412"
  lacquer-gold: "#d9ab58"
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

Three columns on a wide screen: the session list (272px), the session, and a
side panel (320px, wider while it shows a diff). The session column holds a
52px header, the transcript, the dock (queue, a pending request, the composer)
and a 28px status line. Transcript and dock share one centred column of at most
880px.

Spacing uses the 4px scale. Related rows sit 4 to 8px apart, blocks in the
transcript 12px, a new message from the person gets extra space above it, panel
sections 16px of padding.

Below 1100px the side panel overlays the session; below 860px the session list
becomes a drawer opened from the header. On a coarse pointer, controls grow to
40px. The smallest supported width is 390px.

## Elevation & Depth

The page is flat. Depth is stated with a one-pixel rule and a step of paper
tone, not with shadow. Only things that float above the page cast one soft
shadow (`--shadow`): menus, the completion list, dialogs, the palette, the
"Latest" button.

### Named Rules

- **A line or a tone, not both.** A surface is separated by a rule or by a
  change of paper tone. Shadow is reserved for what floats.
- **No glass, no gradient.** Nothing is translucent or blurred, and no fill is a
  gradient.

## Shapes

Corners are nearly square: 2px on hairline elements, 4px on controls and plates,
6px on the composer, request card and floating surfaces. The seal and the small
marks derived from it (message mark, plan step, running pulse) are squares.
Circles are used only for a session's or an agent's state dot. Icons are Lucide
at one stroke weight (1.75), 13 to 17px; there are no emoji.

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

### Chips

Header chips state the model and effort, and the permission mode. They are
buttons that open a menu; choosing sends the same slash command the terminal
uses. A risky permission mode edges its chip in cinnabar, plan mode in gold.

### Plates

A tool result is a plate: a ruled box with a caption row (`paper-2`) and the
machine's text below. The caption reads verb, subject, then facts at the right
(lines changed, exit code, state, duration). Look-ups fold into one "Explored"
plate with a row per call. A delegating call and its agents are one plate with a
row per agent. Long output folds after 14 lines.

### Inputs

The composer and other fields are paper with a `rule-strong` edge that turns ink
on focus. The caret is cinnabar. A line that starts with `!` switches the
composer to mono.

### Navigation

The session list groups sessions by project. A row shows a state mark, the
title, the time, and what is happening when something is. The current row is a
ruled paper box. A session that needs a decision shows the empty seal frame and
"Needs you" in cinnabar.

### The seal

- **Mark**: cinnabar square, K cut out. The K is two terminal glyphs, a cursor
  bar and a chevron, with a cut between them. Brand, favicon.
- **Logotype**: the mark as the initial, then `oder` in Commit Mono Bold, in
  ink. The name is also the command, so it is set in mono. Sidebar, README.
- **Empty frame**: dashed cinnabar square. A decision is pending.
- **Impressions**: allow (check), this session, always, deny (cross, in ink).
  One line in the transcript records each decision under its impression.
- **Press**: answering scales the seal in over 170ms. It is the interface's one
  authored motion; everything else is a 120 to 180ms state change.

The seal is drawn on a 27-unit square with a corner radius of 2. The K is 19
high: a bar 3.5 wide, a cut of 1.2, then a chevron whose arms rise at about 48
degrees and end 4.7 wide, cut level with the bar. It sits 0.3 right of centre,
where it looks centred. In the client the mark is `webui/src/ui/Seal.tsx`, the
logotype `webui/src/ui/Logo.tsx` and the favicon `webui/public/seal.svg`. The
files for use anywhere else are in `docs/assets/`: `koder-mark.svg`, and
`koder-logo.svg` for a light ground with `koder-logo-dark.svg` for a dark one.

### The request card

A pending approval takes the composer's seat: a cinnabar-edged card with the
action, the reason, the exact command or a diff computed from before and after,
the question, and the runtime's own answers with their keys. The highlighted
answer has a cinnabar wash; "no" highlights in ink. The card is bounded in
height so the transcript stays readable.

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
- Add gradients, glass, coloured side stripes, or shadows on things that do not
  float.
- Nest a bordered box inside a bordered box to group content; use a rule.
- Use an emoji or a second icon style.
- Put uppercase tracked labels above headings.
- Animate layout, or add motion beyond a short state change and the seal press.
