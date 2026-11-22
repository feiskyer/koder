// What a reader can do from a message: return to it, send it again, or
// continue from it in a copy of the session.

import { api } from "../../core/api";
import { http } from "../../core/http";
import { store } from "../../core/store";
import type { Block, UserBlock } from "../../core/types";
import { defineMessages } from "../../i18n";

const m = defineMessages(
  {
    noTarget: "This message is no longer part of the stored conversation, so it cannot be returned to.",
    busy: "Wait for the running turn to finish, or stop it first.",
  },
  {
    noTarget: "这条消息已不在保存的对话中，无法回到这里。",
    busy: "请等待当前轮次结束，或先停止它。",
  },
);

export type RewindMode = "conversation" | "code" | "both";

interface Target {
  number: number;
  text: string;
}

const flat = (text: string) => text.replace(/\s+/g, " ").trim();

/** A line typed for the runtime (a command or a shell line), not for the model. */
export const isCommand = (text: string) => /^[/!]/.test(text.trim());

interface Position {
  /** The number `/rewind` knows this prompt by (1 is the newest). */
  number: number;
  /** Its position from the start of the conversation, from 1. */
  ordinal: number;
}

/**
 * Where `target` sits among the prompts the runtime can return to. The
 * transcript also holds command lines, which the stored conversation does
 * not, so the runtime's own list is matched by text and occurrence.
 */
async function locate(session: string, blocks: Block[], target: UserBlock): Promise<Position> {
  const targets = await api.rpc<Target[]>(session, "rewind_targets");
  const prompts = blocks.filter(
    (block): block is UserBlock => block.kind === "user" && !block.steer && !isCommand(block.text),
  );
  const text = flat(target.text);
  let occurrence = 0;
  for (let index = prompts.length - 1; index >= 0; index -= 1) {
    if (flat(prompts[index].text) === text) occurrence += 1;
    if (prompts[index].id === target.id) break;
  }
  const same = targets.filter((entry) => {
    const stored = flat(entry.text);
    return stored === text || (stored.length >= 3900 && text.startsWith(stored));
  });
  const match = same[occurrence - 1];
  if (!match || occurrence === 0) throw new Error(m("noTarget"));
  return { number: match.number, ordinal: targets.length - match.number + 1 };
}

function idle(session: string): boolean {
  const mode = store.session(session).snapshot.mode;
  return mode === "idle" || mode === "stored" || mode === "closed";
}

/** Resolve once `test` holds for the session, or reject after `timeout` ms. */
function until(session: string, test: () => boolean, timeout = 15000): Promise<void> {
  return new Promise((resolve, reject) => {
    if (test()) return resolve();
    const timer = window.setTimeout(() => {
      stop();
      reject(new Error(m("busy")));
    }, timeout);
    const stop = store.subscribe(() => {
      if (!test()) return;
      window.clearTimeout(timer);
      stop();
      resolve();
    });
    void session;
  });
}

/** Return the conversation, the files, or both to where `target` was sent. */
export async function rewindTo(session: string, blocks: Block[], target: UserBlock, mode: RewindMode) {
  if (!idle(session)) throw new Error(m("busy"));
  const { number } = await locate(session, blocks, target);
  await api.submit(session, `/rewind ${number} ${mode}`);
}

/** Take the conversation back to `target` and send the same message again. */
export async function retryFrom(session: string, blocks: Block[], target: UserBlock) {
  if (!idle(session)) throw new Error(m("busy"));
  const { number } = await locate(session, blocks, target);
  const before = store.session(session).prefill?.nonce ?? 0;
  await api.submit(session, `/rewind ${number} conversation`);
  // The command puts the prompt back in the composer; that marks its end.
  await until(session, () => (store.session(session).prefill?.nonce ?? 0) > before && idle(session));
  store.prefill(session, "");
  await api.submit(session, target.text);
}

/** A new session holding the conversation up to and including `target`'s turn. */
export async function forkAt(session: string, blocks: Block[], target: UserBlock): Promise<string> {
  const { ordinal } = await locate(session, blocks, target);
  const { id } = await http.post<{ id: string }>(`/api/library/${encodeURIComponent(session)}/fork`, {
    upto: ordinal,
  });
  return id;
}
