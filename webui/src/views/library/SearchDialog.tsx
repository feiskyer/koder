// Full-text conversation search across titles and stored messages.

import { ArchiveRestore, Search, X } from "lucide-react";
import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { parseTime, relativeTime } from "../../core/format";
import { errorText } from "../../core/http";
import { store } from "../../core/store";
import { defineMessages, t, useLang } from "../../i18n";
import { Badge, Button, Dialog, toast } from "../../ui/form";
import { TailPath } from "../../ui/Inline";
import {
  patchLibrarySession,
  searchLibrary,
  type SearchMatch,
  type SearchRole,
} from "./libraryApi";
import "../../styles/library.css";

const m = defineMessages(
  {
    title: "Search in conversations",
    placeholder: "Search titles, prompts and replies…",
    clear: "Clear query",
    minChars: "Type at least 2 characters to search titles and messages.",
    searching: "Searching…",
    noMatches: "No conversation matches “{query}”.",
    retry: "Try again",
    roleTitle: "title",
    roleUser: "user",
    roleAssistant: "assistant",
    archived: "archived",
    unarchive: "Unarchive",
    unarchived: "Restored to the session list.",
    truncated: "Showing the first {count} matches. Refine your query to see others.",
    countOne: "1 match",
    countMany: "{count} matches",
    hintMove: "navigate",
    hintOpen: "open",
    hintClose: "close",
  },
  {
    title: "在对话内容中搜索",
    placeholder: "搜索标题、提问和回复…",
    clear: "清空搜索词",
    minChars: "输入至少 2 个字符以搜索标题和消息内容。",
    searching: "正在搜索…",
    noMatches: "没有匹配“{query}”的对话。",
    retry: "重试",
    roleTitle: "标题",
    roleUser: "用户",
    roleAssistant: "助手",
    archived: "已归档",
    unarchive: "取消归档",
    unarchived: "已恢复到会话列表。",
    truncated: "仅显示前 {count} 条匹配结果，请缩小搜索范围。",
    countOne: "1 条匹配",
    countMany: "{count} 条匹配",
    hintMove: "移动",
    hintOpen: "打开",
    hintClose: "关闭",
  },
);

const DEBOUNCE_MS = 220;
const MIN_CHARS = 2;
const MAX_CHARS = 200;

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Highlight every case-insensitive occurrence of `query` inside `snippet`. */
function highlightSnippet(snippet: string, query: string): ReactNode {
  const needle = query.trim();
  if (!needle) return snippet;
  const pattern = new RegExp(`(${escapeRegex(needle).replace(/\s+/g, "\\s+")})`, "gi");
  const parts = snippet.split(pattern);
  if (parts.length <= 1) return snippet;
  return parts.map((part, index) =>
    index % 2 === 1 ? (
      <mark key={index} className="lib-hit">
        {part}
      </mark>
    ) : (
      part
    ),
  );
}

function roleLabel(role: SearchRole): string {
  if (role === "title") return m("roleTitle");
  if (role === "user") return m("roleUser");
  return m("roleAssistant");
}

function formatFullTime(stamp: string | null, lang: string): string | undefined {
  const date = parseTime(stamp);
  if (!date) return undefined;
  return date.toLocaleString(lang === "zh" ? "zh-CN" : "en-US", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

export function SearchDialog({
  onOpen,
  onClose,
}: {
  onOpen: (sessionId: string) => void;
  onClose: () => void;
}) {
  const lang = useLang();
  const [query, setQuery] = useState("");
  const [searchedQuery, setSearchedQuery] = useState("");
  const [matches, setMatches] = useState<SearchMatch[]>([]);
  const [truncated, setTruncated] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [active, setActive] = useState(0);
  const [unarchiving, setUnarchiving] = useState<string | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const ticketRef = useRef(0);

  const runSearch = useCallback(async (trimmed: string) => {
    const mine = ++ticketRef.current;
    setLoading(true);
    setError(null);
    try {
      const response = await searchLibrary(trimmed);
      if (mine !== ticketRef.current) return;
      setMatches(response.matches);
      setTruncated(response.truncated);
      setSearchedQuery(trimmed);
      setActive(0);
    } catch (failure) {
      if (mine !== ticketRef.current) return;
      setError(errorText(failure));
      setMatches([]);
      setTruncated(false);
    } finally {
      if (mine === ticketRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  const trimmed = query.trim();

  useEffect(() => {
    if (trimmed.length < MIN_CHARS) {
      ticketRef.current += 1;
      setMatches([]);
      setTruncated(false);
      setSearchedQuery("");
      setLoading(false);
      setError(null);
      setActive(0);
      return;
    }
    const timer = window.setTimeout(() => {
      void runSearch(trimmed);
    }, DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [trimmed, runSearch]);

  useEffect(() => {
    listRef.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
  }, [active, matches]);

  const openMatch = (match: SearchMatch | undefined) => {
    if (!match) return;
    onOpen(match.session);
    onClose();
  };

  const handleUnarchive = async (sessionId: string) => {
    if (unarchiving) return;
    setUnarchiving(sessionId);
    try {
      await patchLibrarySession(sessionId, { archived: false });
      await store.refreshLibrary();
      setMatches((prev) =>
        prev.map((item) => (item.session === sessionId ? { ...item, archived: false } : item)),
      );
      toast(m("unarchived"));
    } catch (failure) {
      toast(errorText(failure), "error");
    } finally {
      setUnarchiving(null);
    }
  };

  const onInputKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Escape") {
      event.preventDefault();
      onClose();
      return;
    }
    if (event.key === "ArrowDown" && matches.length > 0) {
      event.preventDefault();
      setActive((prev) => (prev + 1) % matches.length);
      return;
    }
    if (event.key === "ArrowUp" && matches.length > 0) {
      event.preventDefault();
      setActive((prev) => (prev - 1 + matches.length) % matches.length);
      return;
    }
    if (event.key === "Enter") {
      event.preventDefault();
      if (matches.length > 0 && searchedQuery === trimmed) {
        openMatch(matches[active]);
      } else if (trimmed.length >= MIN_CHARS) {
        void runSearch(trimmed);
      }
    }
  };

  const countLabel =
    searchedQuery && !loading && !error && matches.length > 0
      ? matches.length === 1
        ? m("countOne")
        : m("countMany", { count: matches.length })
      : null;

  return (
    <Dialog
      title={m("title")}
      onClose={onClose}
      size="md"
      footer={
        <div className="lib-search-foot">
          <div className="lib-search-keys">
            <span>
              <kbd>↑</kbd>
              <kbd>↓</kbd>
              {m("hintMove")}
            </span>
            <span>
              <kbd>↵</kbd>
              {m("hintOpen")}
            </span>
            <span>
              <kbd>esc</kbd>
              {m("hintClose")}
            </span>
          </div>
          {countLabel && <span className="mono num">{countLabel}</span>}
        </div>
      }
    >
      <div className="lib-search">
        <div className="lib-search-input">
          <Search size={15} strokeWidth={1.75} aria-hidden />
          <input
            ref={inputRef}
            type="text"
            value={query}
            maxLength={MAX_CHARS}
            autoFocus
            spellCheck={false}
            autoComplete="off"
            placeholder={m("placeholder")}
            aria-label={m("placeholder")}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={onInputKeyDown}
          />
          {query && (
            <button
              type="button"
              className="icon-btn"
              aria-label={m("clear")}
              title={m("clear")}
              onClick={() => {
                setQuery("");
                inputRef.current?.focus();
              }}
            >
              <X size={14} strokeWidth={1.75} aria-hidden />
            </button>
          )}
        </div>

        {trimmed.length < MIN_CHARS ? (
          <p className="lib-search-state">{m("minChars")}</p>
        ) : error ? (
          <div className="lib-search-state">
            <span className="inline-error">{error}</span>
            <Button onClick={() => void runSearch(trimmed)}>{m("retry")}</Button>
          </div>
        ) : loading && matches.length === 0 ? (
          <p className="lib-search-state">{m("searching")}</p>
        ) : !loading && searchedQuery === trimmed && matches.length === 0 ? (
          <p className="lib-search-state">{m("noMatches", { query: trimmed })}</p>
        ) : matches.length > 0 ? (
          <ul ref={listRef} className="lib-results" role="listbox" aria-label={m("title")}>
            {matches.map((match, index) => {
              const title = match.title || t("session.untitled");
              const rel = relativeTime(match.updated_at, lang);
              return (
                <li
                  key={`${match.session}:${match.role}:${index}`}
                  className="lib-match"
                  role="option"
                  aria-selected={index === active}
                  onMouseMove={() => active !== index && setActive(index)}
                >
                  <button
                    type="button"
                    className="lib-match-btn"
                    onClick={() => openMatch(match)}
                  >
                    <div className="lib-match-head">
                      <span className="lib-match-title" title={title}>
                        {title}
                      </span>
                      {rel && (
                        <time
                          className="lib-match-time mono num"
                          title={formatFullTime(match.updated_at, lang)}
                        >
                          {rel}
                        </time>
                      )}
                    </div>
                    <div className="lib-match-meta">
                      <Badge tone={match.role === "user" ? "live" : "plain"}>
                        {roleLabel(match.role)}
                      </Badge>
                      {match.archived && <Badge tone="off">{m("archived")}</Badge>}
                      {match.cwd && <TailPath path={match.cwd} />}
                    </div>
                    <p className="lib-match-snippet">
                      {highlightSnippet(match.snippet, searchedQuery || trimmed)}
                    </p>
                  </button>
                  {match.archived && (
                    <div className="lib-match-aside">
                      <button
                        type="button"
                        className="btn btn-quiet lib-unarchive"
                        disabled={unarchiving === match.session}
                        onClick={(event) => {
                          event.stopPropagation();
                          void handleUnarchive(match.session);
                        }}
                      >
                        <ArchiveRestore size={14} strokeWidth={1.75} aria-hidden />
                        {m("unarchive")}
                      </button>
                    </div>
                  )}
                </li>
              );
            })}
            {truncated && (
              <li className="lib-truncated" role="presentation">
                {m("truncated", { count: matches.length })}
              </li>
            )}
          </ul>
        ) : (
          <p className="lib-search-state">{m("searching")}</p>
        )}
      </div>
    </Dialog>
  );
}
