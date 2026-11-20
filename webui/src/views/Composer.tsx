import { ArrowUp, ImagePlus, Pencil, Square, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type ImageUpload } from "../core/api";
import type { Command, Completion, QueueEntry } from "../core/types";
import { t } from "../i18n";

interface Props {
  session: string;
  running: boolean;
  queue: QueueEntry[];
  suggestion: string;
  prefill: { text: string; nonce: number } | null;
  commands: Command[];
  /** Messages already sent in this session, oldest first. */
  history: string[];
  onShortcuts: () => void;
  disabled?: boolean;
}

interface Attachment extends ImageUpload {
  url: string;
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
  running,
  queue,
  suggestion,
  prefill,
  commands,
  history,
  onShortcuts,
  disabled,
}: Props) {
  const [text, setText] = useState("");
  const [images, setImages] = useState<Attachment[]>([]);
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
    setImages([]);
    setError("");
    try {
      await api.submit(
        session,
        value,
        attached.map(({ name, data }) => ({ name, data })),
      );
    } catch (failure) {
      setText(value);
      setImages(attached);
      setError(t("error.send", { error: (failure as Error).message }));
    }
  };

  const addFiles = async (files: Iterable<File>) => {
    const found = [...files].filter((file) => file.type.startsWith("image/"));
    if (found.length) setImages([...images, ...(await Promise.all(found.map(readImage)))].slice(0, 8));
  };

  // Enter runs what is typed when that is already a whole command or a shell
  // line; otherwise the first suggestion is highlighted and Enter takes it.
  const typed = /^\/(\S*)$/.exec(head)?.[1];
  const whole = head.startsWith("!") || commands.some((command) => command.name === typed);
  const highlighted = chosen || !whole;

  const onKey = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing) return;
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
    if (event.key === "Enter" && !event.shiftKey) {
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
      {error && <p className="inline-error">{error}</p>}
      <div
        className="composer-box"
        data-shell={text.startsWith("!") || undefined}
        onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => {
          event.preventDefault();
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
            <ImagePlus size={16} strokeWidth={1.75} />
          </button>
          <input
            ref={picker}
            type="file"
            accept="image/*"
            multiple
            hidden
            onChange={(event) => {
              void addFiles(event.target.files ?? []);
              event.target.value = "";
            }}
          />
          <span className="hint">
            {text.startsWith("!")
              ? t("composer.hintShell")
              : !running
                ? t("composer.hintIdle")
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
  if (!queue.length) return null;
  const held = queue.some((entry) => entry.held);
  const label = held && !running ? "queue.held" : "queue.steer";
  return (
    <div className="queue">
      <header>
        <span>{t(label, { count: queue.length })}</span>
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
