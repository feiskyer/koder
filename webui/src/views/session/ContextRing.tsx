// How full the model's context is, as a ring beside the message box.

import { tokens } from "../../core/format";
import type { Status } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";

const m = defineMessages(
  {
    title: "Context {percent}% used · {used} of {window} tokens",
    compact: "Compact the conversation",
  },
  {
    title: "上下文已用 {percent}% · {used} / {window} token",
    compact: "压缩对话",
  },
);

interface Props {
  context: NonNullable<Status["context"]>;
  onCompact: () => void;
  disabled?: boolean;
}

const RADIUS = 7;
const LENGTH = 2 * Math.PI * RADIUS;

export function ContextRing({ context, onCompact, disabled }: Props) {
  useLang();
  const percent = Math.min(100, Math.max(0, context.used_percentage));
  const used = Math.round((context.window * percent) / 100);
  const level = percent >= 90 ? "full" : percent >= 70 ? "high" : undefined;
  const label = m("title", { percent: percent.toFixed(0), used: tokens(used), window: tokens(context.window) });
  return (
    <button
      className="ring"
      data-level={level}
      title={`${label}\n${m("compact")}`}
      aria-label={label}
      disabled={disabled}
      onClick={onCompact}
    >
      <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden>
        <circle className="ring-track" cx="9" cy="9" r={RADIUS} />
        <circle
          className="ring-fill"
          cx="9"
          cy="9"
          r={RADIUS}
          strokeDasharray={`${(LENGTH * percent) / 100} ${LENGTH}`}
          transform="rotate(-90 9 9)"
        />
      </svg>
      <span className="mono num">{percent.toFixed(0)}%</span>
    </button>
  );
}
