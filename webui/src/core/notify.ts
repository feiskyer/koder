// Tell the person when a session finishes or waits for them, even when the
// page is in the background: a system notification and, if wanted, a sound.

import { getPrefs } from "./prefs";
import { sessionPath } from "./router";
import { store } from "./store";
import type { SessionItem, SessionState } from "./types";

export type NotifyPermission = "granted" | "denied" | "default" | "unsupported";

export function notifyPermission(): NotifyPermission {
  return typeof Notification === "undefined" ? "unsupported" : Notification.permission;
}

export async function askNotifyPermission(): Promise<NotifyPermission> {
  if (typeof Notification === "undefined") return "unsupported";
  return Notification.permission === "default" ? await Notification.requestPermission() : Notification.permission;
}

let audio: AudioContext | null = null;

function tone(context: AudioContext, frequency: number, start: number, length: number, peak: number) {
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  oscillator.type = "sine";
  oscillator.frequency.value = frequency;
  gain.gain.setValueAtTime(0, start);
  gain.gain.linearRampToValueAtTime(peak, start + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, start + length);
  oscillator.connect(gain).connect(context.destination);
  oscillator.start(start);
  oscillator.stop(start + length + 0.02);
}

/** Play the chosen sound; a no-op for "none" or before any gesture allowed audio. */
export function playSound(kind = getPrefs().sound) {
  if (kind === "none") return;
  try {
    audio ??= new AudioContext();
    if (audio.state === "suspended") void audio.resume();
    const now = audio.currentTime;
    if (kind === "tick") tone(audio, 1040, now, 0.09, 0.07);
    else {
      tone(audio, 784, now, 0.5, 0.08);
      tone(audio, 1175, now + 0.11, 0.7, 0.06);
    }
  } catch {
    // No audio device or not allowed yet: the notification still shows.
  }
}

export interface Notice {
  title: string;
  body: string;
  session?: string;
}

/** Show a system notification when allowed; clicking it opens the session. */
export function showNotice({ title, body, session }: Notice): boolean {
  if (notifyPermission() !== "granted") return false;
  try {
    const notification = new Notification(title, {
      body,
      tag: session ? `koder:${session}` : undefined,
      icon: "/seal.svg",
    });
    notification.onclick = () => {
      window.focus();
      if (session) {
        history.pushState(null, "", sessionPath(session));
        window.dispatchEvent(new PopStateEvent("popstate"));
      }
      notification.close();
    };
    return true;
  } catch {
    return false;
  }
}

interface Copy {
  done: (title: string) => Notice;
  waiting: (title: string) => Notice;
}

const WORKING: SessionState[] = ["running", "starting"];

/**
 * Watch the session list and announce the two moments that need a person:
 * a turn came to rest, or a session is waiting for a decision.
 */
export function watchSessions(copy: () => Copy, viewing: () => string | null): () => void {
  let previous = new Map<string, SessionState>();
  return store.subscribe(() => {
    const next = new Map<string, SessionState>();
    for (const item of store.index) next.set(item.id, item.state);
    const before = previous;
    previous = next;
    if (!before.size) return;
    const prefs = getPrefs();
    for (const item of store.index) {
      const was = before.get(item.id);
      if (!was || was === item.state) continue;
      const seen = !document.hidden && viewing() === item.id;
      announce(item, was, seen, prefs.notifyDone, prefs.notifyInput, copy());
    }
  });
}

function announce(
  item: SessionItem,
  was: SessionState,
  seen: boolean,
  done: "never" | "background" | "always",
  input: boolean,
  copy: Copy,
) {
  const title = item.title || item.id;
  if (item.state === "needs_input" && input && !seen) {
    playSound();
    showNotice({ ...copy.waiting(title), session: item.id });
    return;
  }
  const finished = WORKING.includes(was) && (item.state === "idle" || item.state === "stopped");
  if (!finished || done === "never") return;
  if (done === "background" && seen) return;
  playSound();
  if (!seen) showNotice({ ...copy.done(title), session: item.id });
}
