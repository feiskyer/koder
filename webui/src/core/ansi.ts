// The runtime renders command output with the 16 palette colours; map them to
// roles of this interface's own palette instead of terminal colours.

export interface Span {
  text: string;
  className: string;
}

const COLOR: Record<number, string> = {
  30: "ink3",
  31: "red",
  32: "ink",
  33: "gold",
  34: "ink2",
  35: "red",
  36: "gold",
  37: "ink2",
  90: "ink3",
  91: "red",
  92: "ink",
  93: "gold",
  94: "ink2",
  95: "red",
  96: "gold",
  97: "ink",
};

const SEQUENCE = /\x1b\[([0-9;]*)m/g;

export function parseAnsi(source: string): Span[] {
  const spans: Span[] = [];
  let bold = false;
  let dim = false;
  let italic = false;
  let underline = false;
  let color = "";
  let last = 0;
  const push = (text: string) => {
    if (!text) return;
    const className = [
      bold ? "a-bold" : "",
      dim ? "a-dim" : "",
      italic ? "a-italic" : "",
      underline ? "a-underline" : "",
      color ? `a-${color}` : "",
    ]
      .filter(Boolean)
      .join(" ");
    spans.push({ text, className });
  };
  for (const match of source.matchAll(SEQUENCE)) {
    push(source.slice(last, match.index));
    last = match.index! + match[0].length;
    const codes = match[1] === "" ? [0] : match[1].split(";").map(Number);
    for (let i = 0; i < codes.length; i += 1) {
      const code = codes[i];
      if (code === 0) {
        bold = dim = italic = underline = false;
        color = "";
      } else if (code === 1) bold = true;
      else if (code === 2) dim = true;
      else if (code === 3) italic = true;
      else if (code === 4) underline = true;
      else if (code === 22) bold = dim = false;
      else if (code === 23) italic = false;
      else if (code === 24) underline = false;
      else if (code === 39) color = "";
      else if (code === 38 || code === 48) i += codes[i + 1] === 5 ? 2 : 4;
      else if (COLOR[code]) color = COLOR[code];
    }
  }
  push(source.slice(last));
  // Drop any other escape sequences rather than showing them.
  return spans.map((span) => ({ ...span, text: span.text.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "") }));
}
