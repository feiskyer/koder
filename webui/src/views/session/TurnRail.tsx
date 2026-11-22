// One mark per message the person sent, down the edge of the transcript.
// It shows where the reader is and takes them to any turn in one click.

import { useEffect, useState, type RefObject } from "react";
import { defineMessages, useLang } from "../../i18n";
import { turnLabel, type Turn } from "./turns";

const m = defineMessages({ turns: "Turns in this session" }, { turns: "此会话的轮次" });

interface Props {
  turns: Turn[];
  scroller: RefObject<HTMLElement | null>;
}

export const turnAnchor = (turn: Turn) => `turn-${turn.number}`;

export function TurnRail({ turns, scroller }: Props) {
  useLang();
  const asked = turns.filter((turn) => turn.user);
  const [current, setCurrent] = useState(0);

  useEffect(() => {
    const element = scroller.current;
    if (!element) return;
    const update = () => {
      // The turn whose start is the last one above the reading line.
      const line = element.getBoundingClientRect().top + 96;
      let found = 0;
      for (const node of element.querySelectorAll<HTMLElement>("[data-turn]")) {
        if (node.getBoundingClientRect().top <= line) found = Number(node.dataset.turn);
        else break;
      }
      setCurrent(found);
    };
    update();
    element.addEventListener("scroll", update, { passive: true });
    return () => element.removeEventListener("scroll", update);
  }, [scroller, asked.length]);

  if (asked.length < 3) return null;
  return (
    <nav className="turn-rail" aria-label={m("turns")}>
      {asked.map((turn) => (
        <button
          key={turn.key}
          aria-current={turn.number === current ? "true" : undefined}
          aria-label={turnLabel(turn).slice(0, 80)}
          onClick={() =>
            document.getElementById(turnAnchor(turn))?.scrollIntoView({ block: "start", behavior: "smooth" })
          }
        >
          <i aria-hidden />
          <span className="turn-tip">{turnLabel(turn).slice(0, 140)}</span>
        </button>
      ))}
    </nav>
  );
}
