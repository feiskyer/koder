import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { api } from "../../core/api";
import type { Command, Completion } from "../../core/types";
import {
  applyCompletion,
  computeGhostSuggestion,
  expandAtCommonPrefix,
  insertTrigger,
  wantsCompletion,
} from "./shared";

interface Options {
  area: RefObject<HTMLTextAreaElement | null>;
  text: string;
  setText: (next: string) => void;
  /** Session id when in a live/stored session; omit on the Welcome screen. */
  session?: string;
  /** Whether the session worker is live and ready to answer RPC directly. */
  live?: boolean;
  /** Active project directory for global completion fallback. */
  cwd?: string | null;
  /** Known slash commands and skills (from live worker or catalog). */
  commands?: Command[];
  /** Previous submitted inputs, oldest first. */
  history?: string[];
  /** Post-turn speculative suggestion text. */
  suggestion?: string;
  /** Optional callback triggered before querying (e.g. warming a stored session). */
  onWarm?: () => void;
}

export function useCompletion({
  area,
  text,
  setText,
  session,
  live = false,
  cwd,
  commands = [],
  history = [],
  suggestion = "",
  onWarm,
}: Options) {
  const [items, setItems] = useState<Completion[]>([]);
  const [itemsTrigger, setItemsTrigger] = useState<"" | "/" | "@" | "!">("");
  const [active, setActive] = useState(0);
  const [chosen, setChosen] = useState(false);
  const [head, setHead] = useState("");
  const [cursor, setCursor] = useState(0);
  const [serverExact, setServerExact] = useState(false);
  const [catalog, setCatalog] = useState<Command[]>([]);
  const ticket = useRef(0);

  const triggerKind = (prefix: string): "" | "/" | "@" | "!" => {
    if (!wantsCompletion(prefix)) return "";
    if (prefix.startsWith("/")) return "/";
    if (prefix.startsWith("!")) return "!";
    return "@";
  };

  // When a live session hasn't supplied its commands list yet (Welcome or
  // stored session), fetch the cached project command+skill catalog once so
  // Enter-on-whole-command and mid-input /command ghost text both work.
  useEffect(() => {
    if (commands.length > 0) return;
    let mounted = true;
    void api
      .completeCommands(cwd || undefined)
      .then((loaded) => {
        if (mounted) setCatalog(loaded);
      })
      .catch(() => undefined);
    return () => {
      mounted = false;
    };
  }, [cwd, commands.length]);

  const effectiveCommands = commands.length > 0 ? commands : catalog;

  const close = useCallback(() => {
    ticket.current += 1;
    setItems([]);
    setItemsTrigger("");
    setChosen(false);
    setServerExact(false);
  }, []);

  const query = useCallback(
    (value: string, at: number) => {
      const prefix = value.slice(0, at);
      const nextTrigger = triggerKind(prefix);
      setHead(prefix);
      setCursor(at);
      setChosen(false);
      setServerExact(false);
      const mine = ++ticket.current;
      if (!nextTrigger) {
        setItems([]);
        setItemsTrigger("");
        return;
      }
      if (itemsTrigger && itemsTrigger !== nextTrigger) {
        setItems([]);
        setItemsTrigger("");
      }
      const shellHistory = prefix.startsWith("!")
        ? history.filter((entry) => entry.startsWith("!"))
        : undefined;

      const request =
        session && live
          ? api
              .complete(session, prefix, shellHistory)
              .then((found) => ({ items: found, exact: undefined as boolean | undefined }))
              .catch(() => api.completeGlobal(prefix, cwd ?? undefined, session, shellHistory))
          : api.completeGlobal(prefix, cwd ?? undefined, session, shellHistory);

      void request
        .then((result) => {
          if (mine !== ticket.current) return;
          setItems(result.items);
          setItemsTrigger(result.items.length ? nextTrigger : "");
          setActive(0);
          setChosen(false);
          setServerExact(Boolean(result.exact));
        })
        .catch(() => {
          if (mine === ticket.current) {
            setItems([]);
            setItemsTrigger("");
            setServerExact(false);
          }
        });
    },
    [session, live, cwd, history, itemsTrigger],
  );

  const syncCursor = useCallback(
    (value: string, at: number) => {
      const prefix = value.slice(0, at);
      setCursor(at);
      setHead(prefix);
      if (items.length > 0 && !wantsCompletion(prefix)) {
        close();
      }
    },
    [items.length, close],
  );

  const triggerSymbol = useCallback(
    (symbol: "@" | "/") => {
      const element = area.current;
      const atNow = element ? element.selectionStart : text.length;
      const { next, cursor: at } = insertTrigger(text, atNow, symbol);
      setText(next);
      onWarm?.();
      query(next, at);
      requestAnimationFrame(() => {
        element?.focus();
        element?.setSelectionRange(at, at);
      });
    },
    [area, text, setText, onWarm, query],
  );

  const accept = useCallback(
    (item: Completion) => {
      const element = area.current;
      const atNow = element ? element.selectionStart : text.length;
      const { next, cursor: at, drillDown } = applyCompletion(text, atNow, item);
      setText(next);
      setHead(next.slice(0, at));
      setCursor(at);
      if (!drillDown) close();
      requestAnimationFrame(() => {
        element?.setSelectionRange(at, at);
        element?.focus();
        if (drillDown) query(next, at);
      });
    },
    [area, text, setText, close, query],
  );

  // Enter runs what is typed when that is already a whole known command/skill
  // or a shell line; otherwise the top suggestion is highlighted and Enter takes it.
  const typed = /^\/(\S*)$/.exec(head)?.[1];
  const exactKnown =
    serverExact || (Boolean(typed) && effectiveCommands.some((command) => command.name === typed));
  const whole = head.startsWith("!") || exactKnown;
  const highlighted = chosen || !whole;

  const ghostSuffix = useMemo(() => {
    if (items.length > 0) return "";
    return computeGhostSuggestion({
      text,
      cursor,
      suggestion,
      commands: effectiveCommands,
      history,
    });
  }, [items.length, text, cursor, suggestion, effectiveCommands, history]);

  const acceptGhost = useCallback((): boolean => {
    const element = area.current;
    if (!text && suggestion) {
      setText(suggestion);
      setHead(suggestion);
      setCursor(suggestion.length);
      requestAnimationFrame(() => {
        element?.focus();
        element?.setSelectionRange(suggestion.length, suggestion.length);
      });
      return true;
    }
    if (!ghostSuffix) return false;
    const next = text + ghostSuffix;
    setText(next);
    setHead(next);
    setCursor(next.length);
    requestAnimationFrame(() => {
      element?.focus();
      element?.setSelectionRange(next.length, next.length);
    });
    return true;
  }, [area, text, suggestion, ghostSuffix, setText]);

  const handleKeyDown = useCallback(
    (event: React.KeyboardEvent<HTMLTextAreaElement>): boolean => {
      const element = event.currentTarget;
      const atNow = element.selectionStart;
      const hasSelection = element.selectionStart !== element.selectionEnd;

      if (items.length > 0) {
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          const step = event.key === "ArrowDown" ? 1 : -1;
          setActive((prev) =>
            chosen ? (prev + step + items.length) % items.length : step > 0 ? 0 : items.length - 1,
          );
          setChosen(true);
          return true;
        }
        if (event.key === "Tab" && event.shiftKey) {
          event.preventDefault();
          setActive((prev) => (chosen ? (prev - 1 + items.length) % items.length : items.length - 1));
          setChosen(true);
          return true;
        }
        if (event.key === "Tab") {
          event.preventDefault();
          if (!chosen) {
            const expanded = expandAtCommonPrefix(text, atNow, items);
            if (expanded) {
              setText(expanded.next);
              query(expanded.next, expanded.cursor);
              requestAnimationFrame(() => {
                element.setSelectionRange(expanded.cursor, expanded.cursor);
                element.focus();
              });
              return true;
            }
          }
          accept(items[active]);
          return true;
        }
        if (event.key === "Enter" && !event.shiftKey && !event.metaKey && !event.ctrlKey && highlighted) {
          event.preventDefault();
          accept(items[active]);
          return true;
        }
        if (event.key === "Escape") {
          event.preventDefault();
          close();
          return true;
        }
        return false;
      }

      // Menu is closed: Tab accepts ghost text, or re-opens completion if in a trigger.
      if (event.key === "Tab" && !event.shiftKey) {
        if (acceptGhost()) {
          event.preventDefault();
          return true;
        }
        if (wantsCompletion(text.slice(0, atNow))) {
          event.preventDefault();
          onWarm?.();
          query(text, atNow);
          return true;
        }
        return false;
      }

      // Right arrow at the end of input accepts inline ghost text (mirrors CLI →).
      if (
        event.key === "ArrowRight" &&
        !hasSelection &&
        !event.shiftKey &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.altKey &&
        atNow === text.length &&
        ghostSuffix
      ) {
        event.preventDefault();
        acceptGhost();
        return true;
      }

      return false;
    },
    [items, active, chosen, highlighted, text, ghostSuffix, accept, acceptGhost, close, onWarm, query, setText],
  );

  return {
    items,
    active,
    setActive,
    chosen,
    setChosen,
    head,
    highlighted,
    ghostSuffix,
    query,
    close,
    accept,
    triggerSymbol,
    syncCursor,
    handleKeyDown,
  };
}
