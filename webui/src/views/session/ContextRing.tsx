// Minimalist circular context meter in the composer's bottom-right bar.

import { tokens } from "../../core/format";
import type { Status } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";

const m = defineMessages(
  {
    title: "Context {percent}% used · {used} of {window} tokens",
    compact: "Click to compact conversation",
  },
  {
    title: "上下文已用 {percent}% · {used} / {window} token",
    compact: "点击压缩对话",
  },
);

interface Props {
  context: NonNullable<Status["context"]>;
  onCompact: () => void;
  disabled?: boolean;
}

const RADIUS = 7.5;
const LENGTH = 2 * Math.PI * RADIUS;

export function ContextRing({ context, onCompact, disabled }: Props) {
  useLang();
  const percent = Math.min(100, Math.max(0, context.used_percentage));
  const used = Math.round((context.window * percent) / 100);
  const level = percent >= 90 ? "full" : percent >= 70 ? "high" : undefined;
  const label = m("title", { percent: percent.toFixed(0), used: tokens(used), window: tokens(context.window) });
  const arc = percent > 0 ? Math.max((LENGTH * percent) / 100, 2.2) : 0;
  return (
    <button
      type="button"
      className="ring"
      data-level={level}
      title={`${label}\n${m("compact")}`}
      aria-label={label}
      disabled={disabled}
      onClick={onCompact}
    >
      <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden>
        <circle className="ring-track" cx="10" cy="10" r={RADIUS} />
        {arc > 0 && (
          <circle
            className="ring-fill"
            cx="10"
            cy="10"
            r={RADIUS}
            strokeDasharray={`${arc} ${LENGTH}`}
            transform="rotate(-90 10 10)"
          />
        )}
      </svg>
      <span className="sr-only">{percent.toFixed(0)}%</span>
    </button>
  );
}
