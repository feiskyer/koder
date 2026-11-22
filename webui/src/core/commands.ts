// Commands with a key. Whoever can perform a command registers for it; one
// listener turns key presses into commands, using the person's own chords.

import { useEffect } from "react";
import { COMMAND_IDS, matches, type CommandId } from "./shortcuts";

type Handler = () => void;
const handlers = new Map<CommandId, Handler[]>();

/** Perform `id` with the handler registered last; false when nobody can. */
export function runCommand(id: CommandId): boolean {
  const list = handlers.get(id);
  const handler = list?.[list.length - 1];
  if (!handler) return false;
  handler();
  return true;
}

/** Register `handler` for `id` while the calling component is mounted. */
export function useCommand(id: CommandId, handler: Handler) {
  useEffect(() => {
    const list = handlers.get(id) ?? [];
    handlers.set(id, list);
    const entry: Handler = () => handler();
    list.push(entry);
    return () => {
      const at = list.indexOf(entry);
      if (at >= 0) list.splice(at, 1);
    };
  });
}

let installed = false;

/** Start turning key presses into commands (once per page). */
export function installShortcuts() {
  if (installed) return;
  installed = true;
  window.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || event.isComposing) return;
    for (const id of COMMAND_IDS) {
      if (matches(event, id) && runCommand(id)) {
        event.preventDefault();
        return;
      }
    }
  });
}
