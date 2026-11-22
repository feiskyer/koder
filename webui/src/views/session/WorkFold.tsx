// The compact view's fold: the steps of a turn as one line that opens.

import { ChevronRight } from "lucide-react";
import { useState, type ReactNode } from "react";
import { duration } from "../../core/format";
import { defineMessages, useLang } from "../../i18n";

const m = defineMessages(
  {
    worked: "Worked",
    working: "Working",
    step: "1 step",
    steps: "{count} steps",
  },
  {
    worked: "已完成工作",
    working: "工作中",
    step: "1 步",
    steps: "{count} 步",
  },
);

interface Props {
  steps: number;
  /** Seconds the turn took, once it is known. */
  elapsed?: number;
  live: boolean;
  children: ReactNode;
}

export function WorkFold({ steps, elapsed, live, children }: Props) {
  useLang();
  const [open, setOpen] = useState(false);
  return (
    <section className="work" data-live={live || undefined}>
      <button onClick={() => setOpen(!open)} aria-expanded={open}>
        <ChevronRight className="chev" size={13} strokeWidth={2} data-open={open} />
        <b>{m(live ? "working" : "worked")}</b>
        <span className="mono num">
          {[steps === 1 ? m("step") : steps ? m("steps", { count: steps }) : "", elapsed ? duration(elapsed) : ""]
            .filter(Boolean)
            .join(" · ")}
        </span>
      </button>
      {open && <div className="work-body">{children}</div>}
    </section>
  );
}
