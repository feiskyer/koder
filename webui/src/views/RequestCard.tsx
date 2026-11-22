// A pending decision takes the composer's seat: the command or diff, the
// answers the runtime offers, and an empty seal frame waiting for the press.
// Plan review requests render rich Markdown with per-section inline comments.

import { FileText, MessageSquarePlus, Send, Trash2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../core/api";
import { diffOf, parseDiff } from "../core/tools";
import type { InputRequest } from "../core/types";
import { defineMessages, t, useLang } from "../i18n";
import { inlineCode } from "../ui/Inline";
import { Markdown } from "../ui/Markdown";
import { Seal } from "../ui/Seal";
import { DiffView } from "./blocks";

const pm = defineMessages(
  {
    planTitle: "Plan review",
    raw: "Raw",
    rendered: "Formatted",
    comment: "Comment",
    editComment: "Edit",
    removeComment: "Remove",
    commentPlaceholder: "Add feedback on this section…",
    saveComment: "Save note",
    cancel: "Cancel",
    submitFeedback: "Request revisions ({count} comments)",
    submitFeedbackOne: "Request revisions (1 comment)",
    sectionFallback: "Section {n}",
  },
  {
    planTitle: "计划审阅",
    raw: "原文",
    rendered: "富文本",
    comment: "批注",
    editComment: "编辑",
    removeComment: "删除",
    commentPlaceholder: "为这一节写下修改意见…",
    saveComment: "保存批注",
    cancel: "取消",
    submitFeedback: "附带 {count} 条批注要求修改",
    submitFeedbackOne: "附带 1 条批注要求修改",
    sectionFallback: "第 {n} 节",
  },
);

interface PlanSection {
  id: number;
  heading: string;
  body: string;
}

/** Split Markdown plan into logical reviewable sections while keeping code fences intact. */
function splitPlanSections(source: string): PlanSection[] {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  const hasHeadings = lines.some((line) => /^#{1,4}\s+\S/.test(line));
  const rawChunks: string[] = [];
  let current: string[] = [];
  let inFence = false;

  for (const line of lines) {
    if (/^\s*```/.test(line)) inFence = !inFence;
    const isHeading = !inFence && hasHeadings && /^#{1,4}\s+\S/.test(line);
    const isParaBreak = !inFence && !hasHeadings && line.trim() === "";
    if (isHeading && current.some((l) => l.trim())) {
      rawChunks.push(current.join("\n").trim());
      current = [line];
    } else if (isParaBreak && current.some((l) => l.trim())) {
      rawChunks.push(current.join("\n").trim());
      current = [];
    } else {
      current.push(line);
    }
  }
  if (current.some((l) => l.trim())) rawChunks.push(current.join("\n").trim());

  return rawChunks.map((body, idx) => {
    const first = body.split("\n")[0] ?? "";
    const heading = first.replace(/^#{1,4}\s+/, "").replace(/^[-*\d.]+\s+/, "").trim().slice(0, 72);
    return { id: idx, heading, body };
  });
}

function detectPlanMarkdown(request: InputRequest): string | null {
  const prompt = request.prompt;
  const candidate =
    (prompt.preview?.kind !== "diff" && prompt.preview?.kind !== "command" ? prompt.preview?.text : "") ||
    request.context ||
    (prompt.tool_name === "exit_plan_mode" ? prompt.details : "") ||
    "";
  const text = candidate.trim();
  if (!text) return null;
  const isPlanTool =
    prompt.tool_name === "exit_plan_mode" ||
    String(prompt.preview?.kind ?? "") === "plan" ||
    /\bplan\b|计划/i.test(`${prompt.action ?? ""} ${prompt.question ?? ""} ${prompt.label ?? ""}`);
  const looksRichMarkdown = /^#{1,4}\s+\S/m.test(text) && text.includes("\n");
  return isPlanTool || looksRichMarkdown ? text : null;
}

function PlanReviewBody({
  source,
  comments,
  onChangeComments,
}: {
  source: string;
  comments: Record<number, string>;
  onChangeComments: (next: Record<number, string>) => void;
}) {
  useLang();
  const [raw, setRaw] = useState(false);
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const sections = useMemo(() => splitPlanSections(source), [source]);

  const openEditor = (id: number) => {
    setEditing(id);
    setDraft(comments[id] ?? "");
  };

  const save = (id: number) => {
    const clean = draft.trim();
    const next = { ...comments };
    if (clean) next[id] = clean;
    else delete next[id];
    onChangeComments(next);
    setEditing(null);
    setDraft("");
  };

  const remove = (id: number) => {
    const next = { ...comments };
    delete next[id];
    onChangeComments(next);
    if (editing === id) setEditing(null);
  };

  return (
    <div className="plan-review">
      <div className="plan-review-bar">
        <span className="plan-review-label">
          <FileText size={13} strokeWidth={1.75} aria-hidden />
          {pm("planTitle")}
        </span>
        <button type="button" className="btn btn-quiet plan-raw-btn" onClick={() => setRaw((v) => !v)}>
          {pm(raw ? "rendered" : "raw")}
        </button>
      </div>
      {raw ? (
        <pre className="request-context">{source}</pre>
      ) : (
        <div className="plan-review-sections">
          {sections.map((section) => {
            const note = comments[section.id];
            const isEditing = editing === section.id;
            return (
              <div
                key={section.id}
                className="plan-review-section"
                data-commented={Boolean(note) || undefined}
              >
                <div className="plan-section-body">
                  <Markdown source={section.body} />
                  <button
                    type="button"
                    className="icon-btn plan-comment-trigger"
                    title={pm("comment")}
                    aria-label={`${pm("comment")}: ${section.heading || pm("sectionFallback", { n: section.id + 1 })}`}
                    onClick={() => openEditor(section.id)}
                  >
                    <MessageSquarePlus size={13} strokeWidth={1.75} />
                  </button>
                </div>
                {note && !isEditing && (
                  <div className="plan-note-chip">
                    <p>{note}</p>
                    <span className="plan-note-actions">
                      <button type="button" className="link" onClick={() => openEditor(section.id)}>
                        {pm("editComment")}
                      </button>
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={pm("removeComment")}
                        onClick={() => remove(section.id)}
                      >
                        <Trash2 size={12} strokeWidth={1.75} />
                      </button>
                    </span>
                  </div>
                )}
                {isEditing && (
                  <div className="plan-note-editor">
                    <textarea
                      rows={2}
                      autoFocus
                      value={draft}
                      placeholder={pm("commentPlaceholder")}
                      onChange={(event) => setDraft(event.target.value)}
                      onKeyDown={(event) => {
                        event.stopPropagation();
                        if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                          event.preventDefault();
                          save(section.id);
                        } else if (event.key === "Escape") {
                          event.preventDefault();
                          setEditing(null);
                        }
                      }}
                    />
                    <div className="plan-note-editor-actions">
                      <button type="button" className="btn btn-quiet" onClick={() => setEditing(null)}>
                        {pm("cancel")}
                      </button>
                      <button type="button" className="btn btn-primary" onClick={() => save(section.id)}>
                        {pm("saveComment")}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

interface Props {
  session: string;
  request: InputRequest;
  waiting: number;
}

const SEALS: Record<string, "allow" | "session" | "always" | "deny"> = {
  allow: "allow",
  session: "session",
  always: "always",
  deny: "deny",
};

function Preview({ request }: { request: InputRequest }) {
  const preview = request.prompt.preview;
  if (!preview || !preview.kind) {
    return request.prompt.target ? <pre className="request-command">{request.prompt.target}</pre> : null;
  }
  if (preview.kind === "command") return <pre className="request-command">{preview.text}</pre>;
  if (preview.kind === "diff" && preview.patch) {
    const files = parseDiff(preview.patch);
    if (files.length) return <>{files.map((file, i) => <DiffView key={i} file={file} />)}</>;
  }
  if (preview.kind === "diff") {
    const file = diffOf(preview.path, preview.old, preview.new);
    return (
      <figure className="request-diff">
        <figcaption className="mono">
          <span>{preview.path}</span>
          <span className="num">
            <span className="plus">+{file.added}</span> <span className="minus">−{file.removed}</span>
          </span>
        </figcaption>
        <DiffView file={file} />
      </figure>
    );
  }
  return <pre className="request-command">{preview.text}</pre>;
}

export function RequestCard({ session, request, waiting }: Props) {
  useLang();
  const prompt = request.prompt;
  const choices = prompt.choices ?? [];
  const [index, setIndex] = useState(prompt.default_index ?? 0);
  const [value, setValue] = useState(prompt.default ?? "");
  const [pressed, setPressed] = useState<string | null>(null);
  const [details, setDetails] = useState(false);
  const [planComments, setPlanComments] = useState<Record<number, string>>({});
  const root = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);

  const planMarkdown = useMemo(() => detectPlanMarkdown(request), [request]);
  const planSections = useMemo(
    () => (planMarkdown ? splitPlanSections(planMarkdown) : []),
    [planMarkdown],
  );
  const commentEntries = useMemo(
    () =>
      Object.entries(planComments)
        .map(([idx, note]) => ({ idx: Number(idx), note: note.trim() }))
        .filter((entry) => entry.note.length > 0)
        .sort((a, b) => a.idx - b.idx),
    [planComments],
  );

  useEffect(() => {
    setIndex(prompt.default_index ?? 0);
    setValue(prompt.default ?? "");
    setPressed(null);
    setPlanComments({});
    (input.current ?? root.current)?.focus();
  }, [request.id]);

  const answer = (reply: string, verdict = "") => {
    if (pressed !== null) return;
    setPressed(verdict || reply);
    // Let the seal land before the card leaves.
    window.setTimeout(() => void api.respond(session, request.id, reply), verdict ? 160 : 0);
  };

  const submitPlanFeedback = () => {
    if (pressed !== null || commentEntries.length === 0) return;
    const lines = commentEntries.map(({ idx, note }) => {
      const section = planSections.find((item) => item.id === idx);
      const label = section?.heading || pm("sectionFallback", { n: idx + 1 });
      return `- [${label}]: ${note}`;
    });
    const compiled = `Plan review feedback:\n${lines.join("\n")}`;
    if (choices.length === 0) {
      answer(compiled);
      return;
    }
    const rejectChoice = choices.find((c) => c.verdict === "deny") ?? choices[choices.length - 1];
    setPressed(rejectChoice.verdict || rejectChoice.value);
    window.setTimeout(() => {
      void api.respond(session, request.id, rejectChoice.value).then(() => api.submit(session, compiled));
    }, 160);
  };

  const dismiss = () => void api.cancelRequest(session, request.id);

  const onKey = (event: React.KeyboardEvent) => {
    if (event.nativeEvent.isComposing) return;
    const tag = (event.target as HTMLElement | null)?.tagName;
    if (tag === "TEXTAREA") return;
    if (tag === "INPUT" && event.key !== "Escape") return;
    if (event.key === "Escape") {
      event.preventDefault();
      dismiss();
      return;
    }
    if (!choices.length) return;
    const key = event.key.toLowerCase();
    const byKey = choices.findIndex((choice) => choice.key && choice.key === key);
    const byDigit = /^[1-9]$/.test(key) ? Number(key) - 1 : -1;
    const hit = byKey >= 0 ? byKey : byDigit < choices.length ? byDigit : -1;
    if (hit >= 0) {
      event.preventDefault();
      answer(choices[hit].value, choices[hit].verdict);
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      setIndex((index + step + choices.length) % choices.length);
    } else if (event.key === "Enter") {
      event.preventDefault();
      answer(choices[index].value, choices[index].verdict);
    }
  };

  const approval = prompt.type === "approval";
  const stamp = pressed && SEALS[pressed];
  return (
    <div
      ref={root}
      className="request"
      data-kind={request.kind}
      role="group"
      aria-label={prompt.question || prompt.label}
      tabIndex={-1}
      onKeyDown={onKey}
    >
      <header>
        <div>
          <h2>{approval ? prompt.action : prompt.question || prompt.label.split("\n")[0]}</h2>
          {approval && prompt.reason && <p className="request-reason">{prompt.reason}</p>}
          {request.requester && <p className="request-reason">{t("request.from", { agent: request.requester })}</p>}
        </div>
        {approval && (
          <span className="seal-slot" data-pressed={stamp ? "" : undefined}>
            <Seal size={36} variant={stamp || "empty"} />
          </span>
        )}
      </header>
      {planMarkdown ? (
        <PlanReviewBody
          source={planMarkdown}
          comments={planComments}
          onChangeComments={setPlanComments}
        />
      ) : approval ? (
        <Preview request={request} />
      ) : (
        request.context && <pre className="request-context">{request.context}</pre>
      )}
      {commentEntries.length > 0 && (
        <div className="plan-feedback-bar">
          <button
            type="button"
            className="btn btn-primary"
            disabled={pressed !== null}
            onClick={submitPlanFeedback}
          >
            <Send size={12} strokeWidth={2} aria-hidden />
            {commentEntries.length === 1
              ? pm("submitFeedbackOne")
              : pm("submitFeedback", { count: commentEntries.length })}
          </button>
        </div>
      )}
      {approval && prompt.question && <p className="request-question">{prompt.question}</p>}
      {choices.length > 0 ? (
        <ol className="choices">
          {choices.map((choice, i) => (
            <li key={choice.value}>
              <button
                data-active={i === index || undefined}
                data-verdict={choice.verdict || undefined}
                onMouseEnter={() => setIndex(i)}
                onClick={() => answer(choice.value, choice.verdict)}
              >
                <kbd>{choice.key || i + 1}</kbd>
                <span>{inlineCode(choice.label)}</span>
              </button>
            </li>
          ))}
        </ol>
      ) : (
        <form
          className="request-form"
          onSubmit={(event) => {
            event.preventDefault();
            answer(value);
          }}
        >
          {!prompt.question && prompt.label.includes("\n") && (
            <pre className="request-context">{prompt.label}</pre>
          )}
          <input
            ref={input}
            type={request.secret ? "password" : "text"}
            value={value}
            autoComplete="off"
            aria-label={prompt.label.split("\n")[0]}
            placeholder={request.secret ? t("request.secret") : ""}
            onChange={(event) => setValue(event.target.value)}
          />
          <button className="btn btn-primary">{t("request.submit")}</button>
          <button type="button" className="btn btn-quiet" onClick={dismiss}>
            {t("request.cancel")}
          </button>
        </form>
      )}
      <footer>
        {approval && prompt.details && (
          <button className="link" onClick={() => setDetails(!details)} aria-expanded={details}>
            {t("request.details")}
          </button>
        )}
        {waiting > 0 && <span>{t("request.more", { count: waiting })}</span>}
      </footer>
      {details && <pre className="request-context">{prompt.details}</pre>}
    </div>
  );
}
