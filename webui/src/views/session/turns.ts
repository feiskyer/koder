// The transcript as turns: what the person asked, the work that followed, and
// how it ended. Turns give the rail its stops and the compact view its folds.

import type { Block, SummaryBlock, UserBlock } from "../../core/types";
import { groupBlocks, type Delegation, type ExploredGroup } from "../blocks";

export type Shown = Block | ExploredGroup | Delegation;

export interface Turn {
  key: string;
  /** The message that started the turn; null for what happened outside one. */
  user: UserBlock | null;
  body: Shown[];
  summary: SummaryBlock | null;
  /** Position among turns a person started, from 1; 0 without a message. */
  number: number;
}

export function groupTurns(blocks: Block[]): Turn[] {
  const turns: Turn[] = [];
  let current: Turn | null = null;
  let count = 0;
  const open = (user: UserBlock | null, key: string): Turn => {
    const turn: Turn = { key, user, body: [], summary: null, number: user ? ++count : 0 };
    turns.push(turn);
    return turn;
  };
  for (const item of groupBlocks(blocks)) {
    if (item.kind === "user" && !item.steer) {
      current = open(item, item.id);
      continue;
    }
    // What follows a finished turn without a new message stands on its own.
    if (!current || current.summary) current = open(null, item.id);
    if (item.kind === "summary") current.summary = item;
    else current.body.push(item);
  }
  return turns;
}

const WORK = new Set(["tool", "explored", "delegation", "agents", "reasoning"]);

/** Steps of work in `items`: each tool call counts, grouped look-ups by member. */
export function countSteps(items: Shown[]): number {
  let steps = 0;
  for (const item of items) {
    if (item.kind === "explored") steps += item.members.length;
    else if (item.kind === "tool" || item.kind === "delegation") steps += 1;
  }
  return steps;
}

export interface Folded {
  /** What the compact view folds into one line. */
  work: Shown[];
  /** What stays in view: the answer, or the step being taken right now. */
  rest: Shown[];
  steps: number;
}

/**
 * Split a turn for the compact view. A finished turn keeps its last answer; a
 * running one keeps the step in progress. Turns that failed or were stopped
 * are shown whole, since the work is then the thing to read.
 */
export function foldTurn(turn: Turn, live: boolean): Folded | null {
  if (!turn.user) return null;
  if (turn.summary && turn.summary.outcome !== "complete") return null;
  const body = turn.body;
  let keepFrom = body.length;
  if (live) {
    keepFrom = Math.max(0, body.length - 1);
  } else {
    for (let index = body.length - 1; index >= 0; index -= 1) {
      if (body[index].kind === "assistant") {
        keepFrom = index;
        break;
      }
    }
    if (keepFrom === body.length) return null;
  }
  const work = body.slice(0, keepFrom);
  if (!work.some((item) => WORK.has(item.kind))) return null;
  return { work, rest: body.slice(keepFrom), steps: countSteps(work) };
}

/** Plain text of a turn's start, for the rail and for search. */
export function turnLabel(turn: Turn): string {
  return (turn.user?.text ?? "").replace(/\s+/g, " ").trim();
}
