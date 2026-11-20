// A pending decision takes the composer's seat: the command or diff, the
// answers the runtime offers, and an empty seal frame waiting for the press.

import { useEffect, useRef, useState } from "react";
import { api } from "../core/api";
import { diffOf, parseDiff } from "../core/tools";
import type { InputRequest } from "../core/types";
import { t } from "../i18n";
import { inlineCode } from "../ui/Inline";
import { Seal } from "../ui/Seal";
import { DiffView } from "./blocks";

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
  const prompt = request.prompt;
  const choices = prompt.choices ?? [];
  const [index, setIndex] = useState(prompt.default_index ?? 0);
  const [value, setValue] = useState(prompt.default ?? "");
  const [pressed, setPressed] = useState<string | null>(null);
  const [details, setDetails] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setIndex(prompt.default_index ?? 0);
    setValue(prompt.default ?? "");
    setPressed(null);
    (input.current ?? root.current)?.focus();
  }, [request.id]);

  const answer = (reply: string, verdict = "") => {
    if (pressed !== null) return;
    setPressed(verdict || reply);
    // Let the seal land before the card leaves.
    window.setTimeout(() => void api.respond(session, request.id, reply), verdict ? 160 : 0);
  };
  const dismiss = () => void api.cancelRequest(session, request.id);

  const onKey = (event: React.KeyboardEvent) => {
    if (event.nativeEvent.isComposing) return;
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
      {approval ? (
        <Preview request={request} />
      ) : (
        request.context && <pre className="request-context">{request.context}</pre>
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
