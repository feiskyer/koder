import { ArrowUp, BookTemplate, CornerDownLeft, FileText, Mic, Paperclip, Pencil, Square, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type ImageUpload } from "../core/api";
import { useCommand } from "../core/commands";
import { usePrefs } from "../core/prefs";
import type { Command, Completion, QueueEntry, Status } from "../core/types";
import { defineMessages, t, useLang } from "../i18n";
import { Menu } from "../ui/Menu";
import { useDictation } from "./composer/useDictation";
import { initialVim, vimKey } from "./composer/vim";
import { ContextRing } from "./session/ContextRing";
import { ModePicker, ModelPicker } from "./session/Pickers";

const cm = defineMessages(
  {
    templates: "Prompt templates",
    tplReview: "Review changes",
    tplReviewBody: "Review the uncommitted changes in this repository. Focus on bugs, edge cases, and missing tests.",
    tplTest: "Fix failing tests",
    tplTestBody: "Run the relevant test suite, isolate the root cause of any failure, fix it, and re-run to verify.",
    tplExplain: "Explain architecture",
    tplExplainBody: "Walk me through the architecture, key files, and data flow of this component.",
    tplRefactor: "Plan a refactor",
    tplRefactorBody: "Propose a minimal, step-by-step refactoring plan before editing any files.",
    steerNow: "Send now (interrupt)",
    voiceStart: "Voice dictation",
    voiceStop: "Stop recording ({sec}s)",
    voiceWorking: "Transcribing…",
    voiceDisabled: "Voice dictation is off (Settings › Voice)",
  },
  {
    templates: "提示模板",
    tplReview: "审查代码改动",
    tplReviewBody: "审查当前仓库未提交的改动，重点关注潜在缺陷、边界情况与遗漏的测试。",
    tplTest: "定位并修复测试失败",
    tplTestBody: "运行相关测试套件，找出失败根因，修复代码并重新运行验证。",
    tplExplain: "讲解架构与流程",
    tplExplainBody: "梳理此模块的整体架构、核心文件与数据流。",
    tplRefactor: "规划重构方案",
    tplRefactorBody: "先给出分步、最小化的重构方案，确认后再修改文件。",
    steerNow: "立即打断发送",
    voiceStart: "语音听写",
    voiceStop: "停止录音（{sec}s）",
    voiceWorking: "正在转写…",
    voiceDisabled: "语音听写未开启（设置 › 语音）",
  },
);

const TEMPLATES = [
  ["tplReview", "tplReviewBody"],
  ["tplTest", "tplTestBody"],
  ["tplExplain", "tplExplainBody"],
  ["tplRefactor", "tplRefactorBody"],
] as const;

interface Props {
  session: string;
  cwd?: string | null;
  running: boolean;
  queue: QueueEntry[];
  suggestion: string;
  prefill: { text: string; nonce: number } | null;
  commands: Command[];
  /** Messages already sent in this session, oldest first. */
  history: string[];
  status: Status;
  /** Permission modes this session's runtime offers. */
  modes: string[];
  onShortcuts: () => void;
  disabled?: boolean;
}

interface Attachment extends ImageUpload {
  url: string;
}

interface FileAttachment extends ImageUpload {
  size: number;
}

const MAX_FILE_BYTES = 20 * 1024 * 1024;

function readFile(file: File): Promise<FileAttachment> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => {
      const url = String(reader.result);
      resolve({ name: file.name || "file", data: url.slice(url.indexOf(",") + 1), size: file.size });
    };
    reader.readAsDataURL(file);
  });
}

function fileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function readImage(file: File): Promise<Attachment> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => {
      const url = String(reader.result);
      resolve({ name: file.name || "pasted.png", data: url.slice(url.indexOf(",") + 1), url });
    };
    reader.readAsDataURL(file);
  });
}

export function Composer({
  session,
  cwd,
  running,
  queue,
  suggestion,
  prefill,
  commands,
  history,
  status,
  modes,
  onShortcuts,
  disabled,
}: Props) {
  useLang();
  const prefs = usePrefs();
  useCommand("focusComposer", () => area.current?.focus());
  const [text, setText] = useState("");
  const [images, setImages] = useState<Attachment[]>([]);
  const [files, setFiles] = useState<FileAttachment[]>([]);
  const [vim, setVim] = useState(initialVim);
  const [dragging, setDragging] = useState(false);
  const [items, setItems] = useState<Completion[]>([]);
  const [active, setActive] = useState(0);
  // Whether the person moved through the menu themselves.
  const [chosen, setChosen] = useState(false);
  const [head, setHead] = useState("");
  // Position in the sent-message history while browsing it; null when not.
  const [recall, setRecall] = useState<number | null>(null);
  const [error, setError] = useState("");
  const area = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const ticket = useRef(0);
  const warmed = useRef(false);

  const dictation = useDictation({
    cwd,
    onTranscript: (spoken) => {
      if (!spoken.trim()) return;
      setText((prev) => (prev.trim() ? `${prev.trimEnd()} ${spoken.trim()}` : spoken.trim()));
      area.current?.focus();
    },
  });

  useEffect(() => {
    if (prefill) {
      setText(prefill.text);
      area.current?.focus();
    }
  }, [prefill?.nonce]);

  useEffect(() => {
    const element = area.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 260)}px`;
  }, [text]);

  // Starting the runtime when the composer is first used keeps opening a
  // session to read it free of side effects.
  const warm = useCallback(() => {
    if (warmed.current) return;
    warmed.current = true;
    void api.warm(session).catch(() => (warmed.current = false));
  }, [session]);

  const complete = useCallback(
    (value: string, cursor: number) => {
      const head = value.slice(0, cursor);
      const wants = /(^\/\S*$)|(@\S*$)|(^!\S.*$)/.test(head);
      const mine = ++ticket.current;
      if (!wants) {
        setItems([]);
        return;
      }
      void api
        .complete(session, head)
        .then((found) => {
          if (mine !== ticket.current) return; // A newer keystroke owns the menu.
          setItems(found.slice(0, 12));
          setActive(0);
          setChosen(false);
        })
        .catch(() => setItems([]));
    },
    [session],
  );

  const accept = (item: Completion) => {
    const element = area.current!;
    const cursor = element.selectionStart;
    const start = cursor + item.start;
    const slash = text.startsWith("/") && start <= 1;
    const insert = slash ? `/${item.text} ` : item.text;
    const next = text.slice(0, slash ? 0 : start) + insert + text.slice(cursor);
    setText(next);
    setItems([]);
    requestAnimationFrame(() => {
      const at = (slash ? 0 : start) + insert.length;
      element.setSelectionRange(at, at);
      element.focus();
    });
  };

  const send = async () => {
    const value = text.trim();
    if (!value || disabled) return;
    setText("");
    setItems([]);
    const attached = images;
    const documents = files;
    setImages([]);
    setFiles([]);
    setError("");
    try {
      await api.submit(
        session,
        value,
        attached.map(({ name, data }) => ({ name, data })),
        documents.map(({ name, data }) => ({ name, data })),
      );
      // Sent while a turn runs: the reader may prefer it to cut in at once.
      if (running && prefs.followUp === "steer") await api.interrupt(session, true);
    } catch (failure) {
      setText(value);
      setImages(attached);
      setFiles(documents);
      setError(t("error.send", { error: (failure as Error).message }));
    }
  };

  // Pictures go to the model as pictures; any other file is saved beside the
  // session and named in the message for the model to read.
  const addFiles = async (dropped: Iterable<File>) => {
    const all = [...dropped];
    const pictures = all.filter((file) => file.type.startsWith("image/"));
    const others = all.filter((file) => !file.type.startsWith("image/"));
    const large = others.find((file) => file.size > MAX_FILE_BYTES);
    if (large) setError(t("composer.fileTooLarge", { name: large.name }));
    if (pictures.length) setImages([...images, ...(await Promise.all(pictures.map(readImage)))].slice(0, 8));
    const accepted = others.filter((file) => file.size <= MAX_FILE_BYTES);
    if (accepted.length) setFiles([...files, ...(await Promise.all(accepted.map(readFile)))].slice(0, 10));
  };

  // Enter runs what is typed when that is already a whole command or a shell
  // line; otherwise the first suggestion is highlighted and Enter takes it.
  const typed = /^\/(\S*)$/.exec(head)?.[1];
  const whole = head.startsWith("!") || commands.some((command) => command.name === typed);
  const highlighted = chosen || !whole;

  const onKey = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing) return;
    if (prefs.vim && !items.length && !event.metaKey && !event.altKey) {
      const element = event.currentTarget;
      const result = vimKey(vim, event.key, text, element.selectionStart, event.ctrlKey);
      if (result.state !== vim) setVim(result.state);
      if (result.handled) {
        event.preventDefault();
        if (result.history) document.execCommand(result.history);
        const edit = result.edit;
        if (edit) {
          if (edit.text !== text) setText(edit.text);
          requestAnimationFrame(() => element.setSelectionRange(edit.cursor, edit.cursor));
        }
        return;
      }
    }
    if (items.length) {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        const step = event.key === "ArrowDown" ? 1 : -1;
        setActive(chosen ? (active + step + items.length) % items.length : step > 0 ? 0 : items.length - 1);
        setChosen(true);
        return;
      }
      if (event.key === "Tab" || (event.key === "Enter" && !event.shiftKey && highlighted)) {
        event.preventDefault();
        accept(items[active]);
        return;
      }
      if (event.key === "Escape") {
        event.preventDefault();
        setItems([]);
        return;
      }
    }
    if (event.key === "Tab" && !text && suggestion) {
      event.preventDefault();
      setText(suggestion);
      return;
    }
    if (event.key === "?" && !text) {
      event.preventDefault();
      onShortcuts();
      return;
    }
    // ↑ and ↓ walk the messages already sent, from an empty composer or
    // while still on a recalled one; an edited draft is never replaced.
    if ((event.key === "ArrowUp" || event.key === "ArrowDown") && history.length) {
      const browsing = recall !== null && text === history[recall];
      if (!text || browsing) {
        const at = browsing ? recall! + (event.key === "ArrowUp" ? -1 : 1) : history.length - 1;
        if (event.key === "ArrowDown" && !browsing) return;
        event.preventDefault();
        if (at >= history.length) {
          setRecall(null);
          setText("");
        } else {
          const next = Math.max(0, at);
          setRecall(next);
          setText(history[next]);
        }
        return;
      }
    }
    // The chosen key sends; the other one starts a new line.
    const modified = event.metaKey || event.ctrlKey;
    const sends = prefs.sendKey === "mod-enter" ? modified : !event.shiftKey && !modified;
    if (event.key === "Enter" && sends) {
      event.preventDefault();
      // With nothing typed, Enter sends the messages kept after an interrupt.
      if (!text.trim() && !running && queue.some((entry) => entry.held)) {
        void api.queue(session, "send");
      } else void send();
      return;
    }
    if (event.key === "Escape" && running) {
      event.preventDefault();
      // Esc stops the turn and sends what is queued for it; the button keeps it.
      void api.interrupt(session, queue.some((entry) => !entry.held));
    }
  };

  const steering = queue.some((entry) => !entry.held);
  return (
    <div className="composer">
      {items.length > 0 && (
        <ul className="completions" role="listbox">
          {items.map((item, index) => (
            <li key={`${item.text}:${index}`} role="option" aria-selected={highlighted && index === active}>
              <button onMouseDown={(event) => (event.preventDefault(), accept(item))}>
                <span className="mono">{item.display}</span>
                <span className="completion-meta">{item.meta}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {(error || dictation.error) && <p className="inline-error">{error || dictation.error}</p>}
      <div
        className="composer-box"
        data-shell={text.startsWith("!") || undefined}
        data-dragging={dragging || undefined}
        data-vim={prefs.vim ? vim.mode : undefined}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          void addFiles(event.dataTransfer.files);
        }}
      >
        {images.length > 0 && (
          <ul className="attachments">
            {images.map((image, index) => (
              <li key={index}>
                <img src={image.url} alt={image.name} />
                <button
                  className="icon-btn"
                  aria-label={t("queue.remove")}
                  onClick={() => setImages(images.filter((_, i) => i !== index))}
                >
                  <X size={12} strokeWidth={2} />
                </button>
              </li>
            ))}
          </ul>
        )}
        {files.length > 0 && (
          <ul className="attached-files">
            {files.map((file, index) => (
              <li key={`${file.name}:${index}`}>
                <FileText size={13} strokeWidth={1.75} aria-hidden />
                <span className="mono">{file.name}</span>
                <span className="mono num">{fileSize(file.size)}</span>
                <button
                  className="icon-btn"
                  aria-label={t("queue.remove")}
                  onClick={() => setFiles(files.filter((_, i) => i !== index))}
                >
                  <X size={12} strokeWidth={2} />
                </button>
              </li>
            ))}
          </ul>
        )}
        <textarea
          ref={area}
          rows={1}
          value={text}
          disabled={disabled}
          placeholder={
            !text && suggestion
              ? `${suggestion}  ·  ${t("composer.suggestion")}`
              : running
                ? t("composer.placeholderRunning")
                : t("composer.placeholder")
          }
          aria-label={t("composer.placeholder")}
          onFocus={warm}
          onChange={(event) => {
            setText(event.target.value);
            setHead(event.target.value.slice(0, event.target.selectionStart));
            warm();
            complete(event.target.value, event.target.selectionStart);
          }}
          onKeyDown={onKey}
          onPaste={(event) => void addFiles(event.clipboardData.files)}
        />
        <div className="composer-row">
          <button
            className="icon-btn"
            aria-label={t("composer.attach")}
            title={t("composer.attach")}
            onClick={() => picker.current?.click()}
          >
            <Paperclip size={16} strokeWidth={1.75} />
          </button>
          <input
            ref={picker}
            type="file"
            multiple
            hidden
            onChange={(event) => {
              void addFiles(event.target.files ?? []);
              event.target.value = "";
            }}
          />
          <button
            className="icon-btn dictation-btn"
            type="button"
            disabled={disabled || (!dictation.available && dictation.state === "idle")}
            data-recording={dictation.state === "recording" || undefined}
            data-transcribing={dictation.state === "transcribing" || undefined}
            aria-label={
              dictation.state === "recording"
                ? cm("voiceStop", { sec: dictation.elapsed })
                : dictation.state === "transcribing"
                  ? cm("voiceWorking")
                  : cm("voiceStart")
            }
            title={
              dictation.state === "recording"
                ? cm("voiceStop", { sec: dictation.elapsed })
                : dictation.state === "transcribing"
                  ? cm("voiceWorking")
                  : dictation.available
                    ? cm("voiceStart")
                    : dictation.reason || cm("voiceDisabled")
            }
            onClick={() => void dictation.toggle()}
          >
            <Mic size={15} strokeWidth={1.75} />
          </button>
          <ModelPicker session={session} status={status} />
          <ModePicker session={session} status={status} modes={modes} />
          <Menu
            className="icon-btn"
            label={cm("templates")}
            groups={[
              {
                title: cm("templates"),
                items: TEMPLATES.map(([titleKey, bodyKey]) => ({
                  label: cm(titleKey),
                  onSelect: () => {
                    const snippet = cm(bodyKey);
                    setText((prev) => (prev.trim() ? `${prev.trimEnd()}\n\n${snippet}` : snippet));
                    area.current?.focus();
                  },
                })),
              },
            ]}
          >
            <BookTemplate size={15} strokeWidth={1.75} />
          </Menu>
          {status.context && (
            <ContextRing
              context={status.context}
              disabled={running}
              onCompact={() => void api.submit(session, "/compact")}
            />
          )}
          <span className="hint">
            {prefs.vim && vim.mode === "normal"
              ? t("composer.hintVim")
              : text.startsWith("!")
                ? t("composer.hintShell")
                : !running
                  ? t(prefs.sendKey === "mod-enter" ? "composer.hintIdleMod" : "composer.hintIdle")
                  : steering
                    ? t("composer.hintSteer")
                    : t("composer.hintRunning")}
          </span>
          {running && (
            <button
              className="btn btn-stop"
              onClick={() => void api.interrupt(session, false)}
              title={steering ? t("composer.stopAndSend") : t("composer.stop")}
            >
              <Square size={11} strokeWidth={0} fill="currentColor" />
              {t("composer.stop")}
            </button>
          )}
          <button
            className="btn btn-primary btn-send"
            disabled={!text.trim() || disabled}
            onClick={() => void send()}
          >
            <ArrowUp size={15} strokeWidth={2} />
            {running ? t("composer.queue") : t("composer.send")}
          </button>
        </div>
      </div>
    </div>
  );
}

interface QueueProps {
  session: string;
  queue: QueueEntry[];
  running: boolean;
  onEdit: (text: string) => void;
}

export function QueueStrip({ session, queue, running, onEdit }: QueueProps) {
  useLang();
  if (!queue.length) return null;
  const held = queue.some((entry) => entry.held);
  const label = held && !running ? "queue.held" : "queue.steer";
  return (
    <div className="queue">
      <header>
        <span>{t(label, { count: queue.length })}</span>
        {running && (
          <button className="link" onClick={() => void api.interrupt(session, true)}>
            {cm("steerNow")}
          </button>
        )}
        {held && !running && (
          <button className="link" onClick={() => void api.queue(session, "send")}>
            {t("queue.sendNow")}
          </button>
        )}
      </header>
      <ul>
        {queue.map((entry) => (
          <li key={entry.id}>
            <span>{entry.text}</span>
            {running && (
              <button
                className="icon-btn"
                aria-label={cm("steerNow")}
                title={cm("steerNow")}
                onClick={() => void api.interrupt(session, true)}
              >
                <CornerDownLeft size={12} strokeWidth={2} />
              </button>
            )}
            <button
              className="icon-btn"
              aria-label={t("queue.edit")}
              title={t("queue.edit")}
              onClick={() => {
                // Back to the composer: the message leaves the queue to be rewritten.
                void api.queue(session, "remove", entry.id);
                onEdit(entry.text);
              }}
            >
              <Pencil size={12} strokeWidth={2} />
            </button>
            <button
              className="icon-btn"
              aria-label={t("queue.remove")}
              title={t("queue.remove")}
              onClick={() => void api.queue(session, "remove", entry.id)}
            >
              <X size={13} strokeWidth={2} />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
