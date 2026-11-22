// Controls for settings and management pages. Text commits on blur or Enter,
// so a page can save each change as it is made.

import { Check, ChevronDown, Plus, X } from "lucide-react";
import {
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { errorText } from "../core/http";
import "../styles/form.css";

/* Loading ----------------------------------------------------------------- */

export interface Resource<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  reload: () => Promise<void>;
  set: (value: T) => void;
}

/** Load once per `key`; `reload` fetches again without clearing what is shown. */
export function useResource<T>(load: () => Promise<T>, key: string): Resource<T> {
  const [state, setState] = useState<{ data: T | null; error: string | null; loading: boolean }>({
    data: null,
    error: null,
    loading: true,
  });
  const loader = useRef(load);
  loader.current = load;
  const turn = useRef(0);
  const reload = useCallback(async () => {
    const mine = ++turn.current;
    try {
      const data = await loader.current();
      if (mine === turn.current) setState({ data, error: null, loading: false });
    } catch (error) {
      if (mine === turn.current) setState((old) => ({ ...old, error: errorText(error), loading: false }));
    }
  }, []);
  useEffect(() => {
    setState({ data: null, error: null, loading: true });
    void reload();
  }, [key, reload]);
  const set = useCallback((data: T) => setState({ data, error: null, loading: false }), []);
  return { ...state, reload, set };
}

/* Toasts ------------------------------------------------------------------ */

interface Toast {
  id: number;
  text: string;
  tone: "info" | "error";
}

let toasts: Toast[] = [];
let nextToast = 1;
const toastListeners = new Set<() => void>();
const publish = () => toastListeners.forEach((listener) => listener());

/** Say one short thing at the bottom of the window. */
export function toast(text: string, tone: Toast["tone"] = "info") {
  const id = nextToast++;
  toasts = [...toasts.slice(-2), { id, text, tone }];
  publish();
  window.setTimeout(
    () => {
      toasts = toasts.filter((item) => item.id !== id);
      publish();
    },
    tone === "error" ? 6000 : 2400,
  );
}

/** Run `work`; report a failure as a toast and return whether it succeeded. */
export async function attempt(work: () => Promise<unknown>, done?: string): Promise<boolean> {
  try {
    await work();
    if (done) toast(done);
    return true;
  } catch (error) {
    toast(errorText(error), "error");
    return false;
  }
}

export function Toasts() {
  const items = useSyncExternalStore(
    (listener) => {
      toastListeners.add(listener);
      return () => toastListeners.delete(listener);
    },
    () => toasts,
  );
  return (
    <div className="toasts" role="status" aria-live="polite">
      {items.map((item) => (
        <p key={item.id} className="toast-item" data-tone={item.tone}>
          {item.text}
        </p>
      ))}
    </div>
  );
}

/* Layout ------------------------------------------------------------------ */

export function Page({
  title,
  lead,
  actions,
  children,
  wide,
}: {
  title: string;
  lead?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  wide?: boolean;
}) {
  return (
    <div className="page" data-wide={wide || undefined}>
      <header className="page-head">
        <div>
          <h1>{title}</h1>
          {lead && <p className="page-lead">{lead}</p>}
        </div>
        {actions && <div className="page-actions">{actions}</div>}
      </header>
      {children}
    </div>
  );
}

export function Section({
  title,
  note,
  actions,
  children,
}: {
  title?: string;
  note?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="group">
      {(title || actions) && (
        <header className="group-head">
          <div>
            {title && <h2>{title}</h2>}
            {note && <p className="group-note">{note}</p>}
          </div>
          {actions && <div className="group-actions">{actions}</div>}
        </header>
      )}
      <div className="group-body">{children}</div>
    </section>
  );
}

/** One setting: what it is on the left, its control on the right. */
export function Row({
  label,
  hint,
  code,
  note,
  error,
  stack,
  children,
}: {
  label: ReactNode;
  hint?: ReactNode;
  /** The key as written in the file, shown small for people who edit it by hand. */
  code?: string;
  note?: ReactNode;
  error?: string | null;
  /** Put the control under the label (lists, long text). */
  stack?: boolean;
  children: ReactNode;
}) {
  return (
    <div className="row" data-stack={stack || undefined}>
      <div className="row-text">
        <span className="row-label">{label}</span>
        {hint && <span className="row-hint">{hint}</span>}
        {code && <code className="row-code">{code}</code>}
      </div>
      <div className="row-control">
        {children}
        {note && <span className="row-note">{note}</span>}
        {error && <span className="row-error">{error}</span>}
      </div>
    </div>
  );
}

export function Empty({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      <p>{children}</p>
      {action}
    </div>
  );
}

export function Badge({
  children,
  tone = "plain",
  title,
}: {
  children: ReactNode;
  tone?: "plain" | "live" | "warn" | "off";
  title?: string;
}) {
  return (
    <span className="badge" data-tone={tone} title={title}>
      {children}
    </span>
  );
}

/* Controls ---------------------------------------------------------------- */

interface TextProps {
  value: string;
  onCommit: (value: string) => void;
  placeholder?: string;
  mono?: boolean;
  disabled?: boolean;
  type?: "text" | "password" | "url";
  label?: string;
  wide?: boolean;
  autoFocus?: boolean;
  /** Commit on every keystroke (search boxes, dialogs with their own Save). */
  live?: boolean;
  /** Suggested values, offered while typing. */
  suggest?: string[];
}

export function TextInput({
  value,
  onCommit,
  placeholder,
  mono,
  disabled,
  type = "text",
  label,
  wide,
  autoFocus,
  live,
  suggest,
}: TextProps) {
  const [draft, setDraft] = useState(value);
  const listId = useId();
  useEffect(() => setDraft(value), [value]);
  const commit = () => {
    if (draft !== value) onCommit(draft);
  };
  return (
    <>
    <input
      className="input"
      list={suggest ? listId : undefined}
      data-mono={mono || undefined}
      data-wide={wide || undefined}
      type={type}
      value={draft}
      placeholder={placeholder}
      disabled={disabled}
      aria-label={label}
      autoFocus={autoFocus}
      spellCheck={false}
      autoComplete="off"
      onChange={(event) => {
        setDraft(event.target.value);
        if (live) onCommit(event.target.value);
      }}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") commit();
        if (event.key === "Escape" && draft !== value) {
          event.stopPropagation();
          setDraft(value);
        }
      }}
    />
    {suggest && (
      <datalist id={listId}>
        {suggest.map((item) => (
          <option key={item} value={item} />
        ))}
      </datalist>
    )}
    </>
  );
}

export function TextArea({
  value,
  onCommit,
  placeholder,
  mono,
  rows = 4,
  disabled,
  label,
  live,
}: Omit<TextProps, "type" | "wide"> & { rows?: number }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  return (
    <textarea
      className="input textarea"
      data-mono={mono || undefined}
      value={draft}
      rows={rows}
      placeholder={placeholder}
      disabled={disabled}
      aria-label={label}
      spellCheck={false}
      onChange={(event) => {
        setDraft(event.target.value);
        if (live) onCommit(event.target.value);
      }}
      onBlur={() => draft !== value && onCommit(draft)}
    />
  );
}

export function NumberInput({
  value,
  onCommit,
  placeholder,
  min,
  max,
  disabled,
  label,
}: {
  value: number | null;
  onCommit: (value: number | null) => void;
  placeholder?: string;
  min?: number;
  max?: number;
  disabled?: boolean;
  label?: string;
}) {
  const shown = value === null || value === undefined ? "" : String(value);
  const [draft, setDraft] = useState(shown);
  useEffect(() => setDraft(shown), [shown]);
  const commit = () => {
    if (draft === shown) return;
    if (draft.trim() === "") return onCommit(null);
    const parsed = Number(draft);
    if (!Number.isFinite(parsed)) return setDraft(shown);
    onCommit(Math.min(max ?? Infinity, Math.max(min ?? -Infinity, parsed)));
  };
  return (
    <input
      className="input"
      data-mono
      data-narrow
      inputMode="numeric"
      value={draft}
      placeholder={placeholder}
      disabled={disabled}
      aria-label={label}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => event.key === "Enter" && commit()}
    />
  );
}

export function Toggle({
  checked,
  onChange,
  disabled,
  label,
}: {
  checked: boolean;
  onChange: (value: boolean) => void;
  disabled?: boolean;
  label?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      className="toggle"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
    >
      <span aria-hidden />
    </button>
  );
}

export interface Option<T extends string = string> {
  value: T;
  label: string;
  hint?: string;
}

export function Select<T extends string>({
  value,
  options,
  onChange,
  disabled,
  label,
  placeholder,
}: {
  value: T | "";
  options: Option<T>[];
  onChange: (value: T) => void;
  disabled?: boolean;
  label?: string;
  placeholder?: string;
}) {
  return (
    <span className="select">
      <select
        value={value}
        disabled={disabled}
        aria-label={label}
        onChange={(event) => onChange(event.target.value as T)}
      >
        {placeholder !== undefined && <option value="">{placeholder}</option>}
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
      <ChevronDown size={14} aria-hidden />
    </span>
  );
}

/** A few exclusive choices shown side by side. */
export function Segmented<T extends string>({
  value,
  options,
  onChange,
  disabled,
  label,
}: {
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
  disabled?: boolean;
  label?: string;
}) {
  return (
    <div className="segmented" role="radiogroup" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          role="radio"
          aria-checked={option.value === value}
          title={option.hint}
          disabled={disabled}
          onClick={() => option.value !== value && onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

/** A stored secret: never shown, only replaced or cleared. */
export function SecretInput({
  present,
  onCommit,
  disabled,
  label,
  replaceLabel,
  clearLabel,
  setLabel,
  placeholder,
}: {
  present: boolean;
  onCommit: (value: string | null) => void;
  disabled?: boolean;
  label?: string;
  replaceLabel: string;
  clearLabel: string;
  setLabel: string;
  placeholder?: string;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const done = () => {
    setEditing(false);
    setDraft("");
  };
  if (editing) {
    return (
      <span className="secret">
        <input
          className="input"
          data-mono
          type="password"
          value={draft}
          autoFocus
          autoComplete="new-password"
          aria-label={label}
          placeholder={placeholder}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && draft) {
              onCommit(draft);
              done();
            }
            if (event.key === "Escape") {
              event.stopPropagation();
              done();
            }
          }}
        />
        <button
          type="button"
          className="btn btn-primary"
          disabled={!draft}
          onClick={() => {
            onCommit(draft);
            done();
          }}
        >
          <Check size={14} aria-hidden />
        </button>
        <button type="button" className="icon-btn" onClick={done} aria-label="Cancel">
          <X size={14} aria-hidden />
        </button>
      </span>
    );
  }
  return (
    <span className="secret">
      {present && <span className="secret-mask" aria-hidden>••••••••</span>}
      <button type="button" className="btn btn-primary" disabled={disabled} onClick={() => setEditing(true)}>
        {present ? replaceLabel : setLabel}
      </button>
      {present && (
        <button type="button" className="btn btn-quiet" disabled={disabled} onClick={() => onCommit(null)}>
          {clearLabel}
        </button>
      )}
    </span>
  );
}

/** An ordered list of short strings. */
export function ListInput({
  value,
  onChange,
  placeholder,
  mono = true,
  disabled,
  label,
}: {
  value: string[];
  onChange: (value: string[]) => void;
  placeholder?: string;
  mono?: boolean;
  disabled?: boolean;
  label?: string;
}) {
  const [draft, setDraft] = useState("");
  const add = () => {
    const text = draft.trim();
    if (!text) return;
    if (!value.includes(text)) onChange([...value, text]);
    setDraft("");
  };
  return (
    <div className="list-input" data-mono={mono || undefined}>
      {value.length > 0 && (
        <ul>
          {value.map((item, index) => (
            <li key={`${index}:${item}`}>
              <span>{item}</span>
              <button
                type="button"
                className="icon-btn"
                disabled={disabled}
                aria-label={`Remove ${item}`}
                onClick={() => onChange(value.filter((_, at) => at !== index))}
              >
                <X size={13} aria-hidden />
              </button>
            </li>
          ))}
        </ul>
      )}
      <span className="list-add">
        <input
          className="input"
          data-mono={mono || undefined}
          value={draft}
          placeholder={placeholder}
          disabled={disabled}
          aria-label={label}
          spellCheck={false}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              add();
            }
          }}
        />
        <button type="button" className="icon-btn" disabled={disabled || !draft.trim()} onClick={add} aria-label="Add">
          <Plus size={14} aria-hidden />
        </button>
      </span>
    </div>
  );
}

/** Name and value pairs (environment variables, headers). */
export function KeyValueInput({
  value,
  onChange,
  keyPlaceholder = "NAME",
  valuePlaceholder = "value",
  disabled,
  secret,
}: {
  value: Record<string, string>;
  onChange: (value: Record<string, string>) => void;
  keyPlaceholder?: string;
  valuePlaceholder?: string;
  disabled?: boolean;
  /** Mask values; they stay editable. */
  secret?: boolean;
}) {
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const entries = Object.entries(value);
  const add = () => {
    const key = name.trim();
    if (!key) return;
    onChange({ ...value, [key]: text });
    setName("");
    setText("");
  };
  return (
    <div className="kv-input">
      {entries.map(([key, item]) => (
        <div className="kv-row" key={key}>
          <code>{key}</code>
          <TextInput
            value={item}
            mono
            type={secret ? "password" : "text"}
            disabled={disabled}
            label={key}
            onCommit={(next) => onChange({ ...value, [key]: next })}
          />
          <button
            type="button"
            className="icon-btn"
            disabled={disabled}
            aria-label={`Remove ${key}`}
            onClick={() => {
              const rest = { ...value };
              delete rest[key];
              onChange(rest);
            }}
          >
            <X size={13} aria-hidden />
          </button>
        </div>
      ))}
      <div className="kv-row kv-add">
        <input
          className="input"
          data-mono
          value={name}
          placeholder={keyPlaceholder}
          disabled={disabled}
          spellCheck={false}
          onChange={(event) => setName(event.target.value)}
          onKeyDown={(event) => event.key === "Enter" && add()}
        />
        <input
          className="input"
          data-mono
          type={secret ? "password" : "text"}
          value={text}
          placeholder={valuePlaceholder}
          disabled={disabled}
          spellCheck={false}
          autoComplete="off"
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => event.key === "Enter" && add()}
        />
        <button type="button" className="icon-btn" disabled={disabled || !name.trim()} onClick={add} aria-label="Add">
          <Plus size={14} aria-hidden />
        </button>
      </div>
    </div>
  );
}

export function Button({
  children,
  onClick,
  kind = "plain",
  disabled,
  busy,
  title,
  type = "button",
}: {
  children: ReactNode;
  onClick?: () => void | Promise<unknown>;
  /** `decide` is the one cinnabar action on a surface: the thing the person commits to. */
  kind?: "plain" | "quiet" | "decide" | "danger";
  disabled?: boolean;
  busy?: boolean;
  title?: string;
  type?: "button" | "submit";
}) {
  const [running, setRunning] = useState(false);
  const className =
    kind === "quiet" ? "btn btn-quiet" : kind === "decide" ? "btn btn-decide" : kind === "danger" ? "btn btn-danger" : "btn btn-primary";
  return (
    <button
      type={type}
      className={className}
      title={title}
      disabled={disabled || busy || running}
      data-busy={busy || running || undefined}
      onClick={async () => {
        const result = onClick?.();
        if (result instanceof Promise) {
          setRunning(true);
          try {
            await result;
          } finally {
            setRunning(false);
          }
        }
      }}
    >
      {children}
    </button>
  );
}

/** A modal sheet. Escape and a click outside close it. */
export function Dialog({
  title,
  detail,
  onClose,
  children,
  footer,
  size = "md",
}: {
  title: string;
  detail?: string;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
  size?: "sm" | "md" | "lg";
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const heading = useId();
  useEffect(() => {
    const node = ref.current;
    if (node && !node.open) node.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      className="dialog sheet"
      data-size={size}
      aria-labelledby={heading}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onMouseDown={(event) => event.target === ref.current && onClose()}
    >
      <header>
        <h2 id={heading}>{title}</h2>
        {detail && <span className="mono">{detail}</span>}
        <span className="spacer" />
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
          <X size={15} aria-hidden />
        </button>
      </header>
      <div className="sheet-body">{children}</div>
      {footer && <footer>{footer}</footer>}
    </dialog>
  );
}

/** A labelled field inside a dialog, stacked. */
export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}

/** Ask before something that cannot be undone. */
export function confirmAction(message: string): boolean {
  return window.confirm(message);
}
