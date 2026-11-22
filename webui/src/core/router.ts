import { useSyncExternalStore } from "react";

const listeners = new Set<() => void>();
const notify = () => listeners.forEach((listener) => listener());
window.addEventListener("popstate", notify);

export function navigate(path: string, replace = false) {
  if (path === location.pathname) return;
  if (replace) history.replaceState(null, "", path);
  else history.pushState(null, "", path);
  notify();
}

export const sessionPath = (id: string) => `/s/${encodeURIComponent(id)}`;

export type Route =
  | { page: "start" }
  | { page: "settings"; section?: string }
  | { page: "automations" }
  | { page: "inbox" }
  | { page: "session"; id: string };

export function useRoute(): Route {
  const path = useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => location.pathname,
  );
  const settings = /^\/settings(?:\/([a-z-]+))?$/.exec(path);
  if (settings) return { page: "settings", section: settings[1] };
  if (path === "/automations") return { page: "automations" };
  if (path === "/inbox") return { page: "inbox" };
  const match = /^\/s\/(.+)$/.exec(path);
  return match ? { page: "session", id: decodeURIComponent(match[1]) } : { page: "start" };
}
