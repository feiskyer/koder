// Session state for the client: one socket, a reducer per session, and
// subscriptions React reads through useSyncExternalStore.

import { useSyncExternalStore } from "react";
import { api } from "./api";
import { http } from "./http";
import type { Block, Holder, SessionItem, Snapshot } from "./types";

/** What the person did with a session, apart from talking in it. */
export interface LibraryFlags {
  pinned?: boolean;
  archived?: boolean;
  archived_at?: string | null;
  /** When it was last opened; later activity makes it unread. */
  read_at?: string | null;
}

export interface SessionView {
  id: string;
  loaded: boolean;
  missing: boolean;
  live: boolean;
  cwd: string | null;
  seq: number;
  blocks: Block[];
  snapshot: Snapshot;
  notice: string;
  prefill: { text: string; nonce: number } | null;
  /** Who else is driving the session; it is read-only here while they do. */
  held: Holder | null;
}

const EMPTY: Snapshot = {
  blocks: [],
  omitted: 0,
  requests: [],
  queue: [],
  status: {},
  commands: [],
  agents: [],
  mode: "stored",
  activity: null,
  ready: null,
  suggestion: "",
  exit: null,
};

function blank(id: string): SessionView {
  return {
    id,
    loaded: false,
    missing: false,
    live: false,
    cwd: null,
    seq: 0,
    blocks: [],
    snapshot: EMPTY,
    notice: "",
    prefill: null,
    held: null,
  };
}

type Listener = () => void;

class Store {
  private sessions = new Map<string, SessionView>();
  private order = new Map<string, string[]>();
  private byId = new Map<string, Map<string, Block>>();
  private listeners = new Set<Listener>();
  private socket: WebSocket | null = null;
  private wanted = new Set<string>();
  private retry = 0;
  private noticeTimers = new Map<string, number>();
  private arrivals = new Map<string, string>();
  index: SessionItem[] = [];
  indexLoaded = false;
  library: Record<string, LibraryFlags> = {};
  connected = false;
  version = 0;
  onRedirect: ((from: string, to: string) => void) | null = null;

  subscribe = (listener: Listener) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private emit() {
    this.version += 1;
    for (const listener of this.listeners) listener();
  }

  session(id: string): SessionView {
    let view = this.sessions.get(id);
    if (!view) {
      view = blank(id);
      this.sessions.set(id, view);
    }
    return view;
  }

  private patch(id: string, change: Partial<SessionView>) {
    this.sessions.set(id, { ...this.session(id), ...change });
  }

  // -- socket ---------------------------------------------------------------

  connect() {
    if (this.socket && this.socket.readyState <= WebSocket.OPEN) return;
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${scheme}://${location.host}/api/events`);
    this.socket = socket;
    socket.onopen = () => {
      this.retry = 0;
      this.connected = true;
      for (const id of this.wanted) this.sendSubscribe(id);
      void this.refreshIndex();
      this.emit();
    };
    socket.onmessage = (message) => {
      try {
        this.receive(JSON.parse(message.data));
      } catch (error) {
        console.error("Dropped an event", error);
      }
    };
    socket.onclose = () => {
      if (this.socket !== socket) return;
      this.connected = false;
      this.emit();
      // Reconnect with backoff; each session resumes from its last event.
      const delay = Math.min(8000, 400 * 2 ** this.retry) + Math.random() * 300;
      this.retry += 1;
      window.setTimeout(() => this.connect(), delay);
    };
  }

  private sendSubscribe(id: string) {
    const view = this.session(id);
    const since = view.loaded && view.live ? view.seq : undefined;
    this.socket?.send(JSON.stringify({ op: "subscribe", session: id, since }));
  }

  watch(id: string) {
    if (this.wanted.has(id)) return;
    this.wanted.add(id);
    if (this.socket?.readyState === WebSocket.OPEN) this.sendSubscribe(id);
    else this.connect();
  }

  unwatch(id: string) {
    if (!this.wanted.delete(id)) return;
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ op: "unsubscribe", session: id }));
    }
  }

  /** Read a session again from the gateway (its stored state may have moved on). */
  reload(id: string) {
    this.unwatch(id);
    this.patch(id, { loaded: false, live: false });
    this.watch(id);
  }

  async refreshIndex() {
    try {
      const [{ sessions }] = await Promise.all([api.sessions(), this.refreshLibrary()]);
      this.index = sessions;
      this.indexLoaded = true;
      this.emit();
    } catch (error) {
      console.error(error);
    }
  }

  async refreshLibrary() {
    try {
      const { sessions } = await http.get<{ sessions: Record<string, LibraryFlags> }>("/api/library");
      this.library = sessions ?? {};
      this.emit();
    } catch {
      // The flags are an extra: the list still works without them.
    }
  }

  /** Change a session's flags here at once and on the gateway. */
  async flag(id: string, change: { pinned?: boolean; archived?: boolean; read?: true }) {
    const now = new Date().toISOString();
    const { read, ...kept } = change;
    this.library = {
      ...this.library,
      [id]: {
        ...this.library[id],
        ...kept,
        ...(read ? { read_at: now } : {}),
        ...(change.archived ? { archived_at: now } : {}),
      },
    };
    this.emit();
    try {
      await http.patch(`/api/library/${encodeURIComponent(id)}`, change);
    } catch {
      await this.refreshLibrary();
    }
  }

  // -- reduction ------------------------------------------------------------

  private setBlocks(id: string, blocks: Block[]) {
    this.byId.set(id, new Map(blocks.map((block) => [block.id, block])));
    this.order.set(
      id,
      blocks.map((block) => block.id),
    );
  }

  private materialize(id: string): Block[] {
    const byId = this.byId.get(id)!;
    return this.order.get(id)!.map((key) => byId.get(key)!);
  }

  private receive(event: any) {
    const type: string = event.type;
    if (type === "pong") return;
    if (type === "index") {
      this.applyIndex(event);
      return;
    }
    const id: string = event.session;
    if (!id) return;
    if (type === "gone") {
      this.patch(id, { loaded: true, missing: true });
      this.emit();
      return;
    }
    if (type === "redirect") {
      // The command's own words, shown where the person lands.
      const target: string = event.session_id;
      this.arrivals.set(target, event.clear ? "Cleared · new session" : `Switched to session: ${target}`);
      if (this.session(target).loaded) this.arrive(target);
      this.onRedirect?.(id, target);
      return;
    }
    if (type === "snapshot") {
      this.setBlocks(id, event.snapshot.blocks);
      this.patch(id, {
        loaded: true,
        missing: false,
        live: event.live,
        cwd: event.cwd,
        seq: event.seq,
        blocks: event.snapshot.blocks,
        snapshot: event.snapshot,
        held: event.held ?? null,
      });
      this.arrive(id);
      this.emit();
      return;
    }
    const view = this.session(id);
    if (!view.loaded) return;
    if (typeof event.seq === "number") {
      if (event.seq <= view.seq) return;
      view.seq = event.seq;
    }
    const snapshot = { ...view.snapshot };
    let blocks = view.blocks;
    let notice = view.notice;
    let prefill = view.prefill;
    switch (type) {
      case "block":
        blocks = this.applyBlock(id, event) ?? blocks;
        break;
      case "history":
        this.setBlocks(id, event.blocks);
        blocks = event.blocks;
        snapshot.omitted = event.omitted ?? 0;
        break;
      case "request":
        snapshot.requests =
          event.op === "open"
            ? [...snapshot.requests.filter((r) => r.id !== event.id), event]
            : snapshot.requests.filter((r) => r.id !== event.id);
        break;
      case "queue":
        snapshot.queue = event.entries;
        break;
      case "status":
        snapshot.status = event.status;
        break;
      case "commands":
        snapshot.commands = event.commands;
        snapshot.agents = event.agents;
        break;
      case "mode":
        snapshot.mode = event.mode;
        break;
      case "activity":
        snapshot.activity = event.activity;
        break;
      case "ready":
        snapshot.ready = event;
        break;
      case "suggestion":
        snapshot.suggestion = event.text;
        break;
      case "notice":
        notice = event.text ?? "";
        this.expireNotice(id, notice);
        break;
      case "prefill":
        prefill = { text: event.text, nonce: Date.now() };
        break;
      case "exit":
        snapshot.exit = event;
        snapshot.mode = "closed";
        snapshot.activity = null;
        snapshot.requests = [];
        break;
      default:
        break;
    }
    this.sessions.set(id, {
      ...view,
      live: type === "exit" ? false : view.live,
      blocks,
      snapshot,
      notice,
      prefill,
    });
    this.emit();
  }

  /** Put text in a session's composer, as a command menu or a palette does. */
  prefill(id: string, text: string) {
    this.patch(id, { prefill: { text, nonce: Date.now() } });
    this.emit();
  }

  /** Prepend a page of earlier history blocks without disturbing newer blocks. */
  prependHistory(id: string, older: Block[], omitted: number) {
    const view = this.session(id);
    const byId = this.byId.get(id) ?? new Map<string, Block>();
    const order = this.order.get(id) ?? [];
    this.byId.set(id, byId);
    this.order.set(id, order);
    const added: string[] = [];
    for (const block of older) {
      if (byId.has(block.id)) continue;
      byId.set(block.id, block);
      added.push(block.id);
    }
    if (added.length) order.unshift(...added);
    const snapshot = { ...view.snapshot, omitted };
    this.sessions.set(id, {
      ...view,
      blocks: this.materialize(id),
      snapshot,
    });
    this.emit();
  }

  private arrive(id: string) {
    const text = this.arrivals.get(id);
    if (!text) return;
    this.arrivals.delete(id);
    const blocks = this.applyBlock(id, {
      op: "put",
      block: { id: `local:arrival:${Date.now()}`, kind: "notice", text, level: "info" },
    });
    if (blocks) this.patch(id, { blocks });
    this.emit();
  }

  private expireNotice(id: string, text: string) {
    window.clearTimeout(this.noticeTimers.get(id));
    if (!text) return;
    this.noticeTimers.set(
      id,
      window.setTimeout(() => {
        if (this.session(id).notice === text) {
          this.patch(id, { notice: "" });
          this.emit();
        }
      }, 4500),
    );
  }

  private applyBlock(id: string, event: any): Block[] | null {
    const byId = this.byId.get(id) ?? new Map<string, Block>();
    const order = this.order.get(id) ?? [];
    this.byId.set(id, byId);
    this.order.set(id, order);
    if (event.op === "put") {
      const block: Block = event.block;
      if (!byId.has(block.id)) {
        let at = event.after ? order.indexOf(event.after) : -1;
        if (at < 0) order.push(block.id);
        else {
          // Records made while the turn ran (a decision, a steer message)
          // already follow `after`; what the turn shows next comes later.
          const prefix = `${event.turn}:`;
          while (event.turn && at + 1 < order.length && !order[at + 1].startsWith(prefix)) at += 1;
          order.splice(at + 1, 0, block.id);
        }
      }
      byId.set(block.id, block);
    } else if (event.op === "append") {
      const block = byId.get(event.id);
      if (!block || !("text" in block)) return null;
      byId.set(event.id, { ...block, text: (block.text ?? "") + event.text } as Block);
    } else if (event.op === "remove") {
      if (!byId.delete(event.id)) return null;
      order.splice(order.indexOf(event.id), 1);
    } else if (event.op === "order") {
      const wanted: string[] = event.ids.filter((key: string) => byId.has(key));
      const slots = order.flatMap((key, index) => (wanted.includes(key) ? [index] : []));
      slots.forEach((slot, index) => (order[slot] = wanted[index]));
    }
    return this.materialize(id);
  }

  private applyIndex(event: any) {
    const item = event.session;
    if (!item?.id) return;
    if (event.op === "remove") {
      this.index = this.index.filter((entry) => entry.id !== item.id);
      this.emit();
      return;
    }
    const at = this.index.findIndex((entry) => entry.id === item.id);
    if (at < 0) {
      void this.refreshIndex();
      return;
    }
    const merged = { ...this.index[at], ...item, title: item.title ?? this.index[at].title };
    this.index = [...this.index.slice(0, at), merged, ...this.index.slice(at + 1)];
    if (event.op === "update" && !item.live) void this.refreshIndex();
    this.emit();
  }
}

export const store = new Store();

export function useStore<T>(select: (current: Store) => T): T {
  return useSyncExternalStore(store.subscribe, () => select(store));
}

export function useSession(id: string): SessionView {
  return useSyncExternalStore(store.subscribe, () => store.session(id));
}
