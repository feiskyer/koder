import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";

export interface MenuItem {
  label: string;
  /** Optional leading icon rendered beside the label. */
  icon?: ReactNode;
  /** Marks the current choice of a group. */
  checked?: boolean;
  /** A short note set after the label. */
  hint?: string;
  /** The choice removes or stops something. */
  danger?: boolean;
  disabled?: boolean;
  onSelect: () => void;
}

export interface MenuGroup {
  title?: string;
  items: MenuItem[];
}

interface Props {
  label: string;
  className?: string;
  groups: MenuGroup[];
  children: ReactNode;
  dataMode?: string;
  /** Anchor edge relative to the trigger button. Defaults to "right". */
  align?: "left" | "right";
  disabled?: boolean;
}

/** A button that opens a short list of choices anchored to it. */
export function Menu({ label, className = "", groups, children, dataMode, align = "right", disabled }: Props) {
  const [open, setOpen] = useState(false);
  const [place, setPlace] = useState<CSSProperties>({});
  const root = useRef<HTMLSpanElement>(null);

  const toggle = () => {
    if (disabled) return;
    const rect = root.current?.getBoundingClientRect();
    if (rect && !open) {
      // Fixed to the viewport: a scrolling list around the button cannot clip it.
      const upward = rect.bottom > window.innerHeight - 240;
      const horizontal =
        align === "left"
          ? { left: Math.max(8, Math.min(rect.left, window.innerWidth - 240)) }
          : { right: Math.max(8, window.innerWidth - rect.right) };
      setPlace({
        ...horizontal,
        ...(upward ? { bottom: window.innerHeight - rect.top + 6 } : { top: rect.bottom + 6 }),
      });
    }
    setOpen(!open);
  };

  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    root.current?.querySelector<HTMLButtonElement>('[role^="menuitem"]')?.focus();
    return () => document.removeEventListener("mousedown", close);
  }, [open]);

  const onKey = (event: React.KeyboardEvent) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      setOpen(false);
      root.current?.querySelector<HTMLButtonElement>(".menu-button")?.focus();
      return;
    }
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const items = [...(root.current?.querySelectorAll<HTMLButtonElement>('[role^="menuitem"]') ?? [])];
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const next = (at + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items[next]?.focus();
  };

  return (
    <span className="menu" ref={root} onKeyDown={onKey}>
      <button
        type="button"
        className={`menu-button ${className}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={label}
        title={label}
        data-mode={dataMode}
        disabled={disabled}
        onClick={(event) => {
          event.stopPropagation();
          toggle();
        }}
      >
        {children}
      </button>
      {open && (
        <div className="menu-list" role="menu" aria-label={label} style={place}>
          {groups.map((group, index) => (
            <div key={index} role="group" aria-label={group.title}>
              {group.title && <p>{group.title}</p>}
              {group.items.map((item) => (
                <button
                  type="button"
                  key={item.label}
                  role={item.checked === undefined ? "menuitem" : "menuitemradio"}
                  aria-checked={item.checked}
                  disabled={item.disabled}
                  data-danger={item.danger || undefined}
                  onClick={(event) => {
                    event.stopPropagation();
                    setOpen(false);
                    item.onSelect();
                  }}
                >
                  <span className="menu-item-main">
                    {item.icon}
                    <span>{item.label}</span>
                  </span>
                  {item.hint && <span className="menu-hint">{item.hint}</span>}
                </button>
              ))}
            </div>
          ))}
        </div>
      )}
    </span>
  );
}
