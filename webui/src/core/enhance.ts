// Typeset mathematics and draw diagrams inside rendered Markdown. Both
// libraries are loaded on first use, so answers without them cost nothing.

let katexLoad: Promise<typeof import("katex")> | null = null;
let mermaidLoad: Promise<typeof import("mermaid")> | null = null;
let diagramCount = 0;

function token(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

async function typeset(nodes: HTMLElement[]) {
  katexLoad ??= import("katex");
  const katex = (await katexLoad).default;
  for (const node of nodes) {
    const source = node.dataset.tex ?? "";
    try {
      // MathML is typeset by the browser itself: no fonts or styles to ship.
      node.innerHTML = katex.renderToString(source, {
        output: "mathml",
        displayMode: node.dataset.display === "1",
        throwOnError: false,
        errorColor: "currentColor",
        strict: "ignore",
      });
    } catch {
      node.textContent = source;
    }
  }
}

async function draw(figures: HTMLElement[]) {
  mermaidLoad ??= import("mermaid");
  const mermaid = (await mermaidLoad).default;
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: "strict",
    theme: "base",
    fontFamily: token("--font-sans") || "sans-serif",
    themeVariables: {
      background: token("--paper"),
      primaryColor: token("--paper-2"),
      primaryTextColor: token("--ink"),
      primaryBorderColor: token("--rule-strong"),
      secondaryColor: token("--paper-3"),
      secondaryTextColor: token("--ink"),
      secondaryBorderColor: token("--rule-strong"),
      tertiaryColor: token("--paper"),
      tertiaryTextColor: token("--ink-2"),
      tertiaryBorderColor: token("--rule"),
      lineColor: token("--ink-2"),
      textColor: token("--ink"),
      mainBkg: token("--paper-2"),
      nodeBorder: token("--rule-strong"),
      clusterBkg: token("--paper"),
      clusterBorder: token("--rule"),
      edgeLabelBackground: token("--paper"),
      noteBkgColor: token("--gold-wash"),
      noteTextColor: token("--ink"),
      noteBorderColor: token("--gold-rule"),
      actorBkg: token("--paper-2"),
      actorBorder: token("--rule-strong"),
      signalColor: token("--ink-2"),
      labelBoxBkgColor: token("--paper-2"),
      labelBoxBorderColor: token("--rule-strong"),
      activationBkgColor: token("--paper-3"),
      activationBorderColor: token("--rule-strong"),
    },
  });
  for (const figure of figures) {
    const source = figure.querySelector("pre")?.textContent ?? "";
    try {
      const { svg } = await mermaid.render(`koder-diagram-${++diagramCount}`, source);
      const drawing = document.createElement("div");
      drawing.className = "diagram";
      drawing.innerHTML = svg;
      figure.before(drawing);
      figure.dataset.drawn = "1";
    } catch {
      // The source stays readable when it is not a valid diagram.
      document.getElementById(`dkoder-diagram-${diagramCount}`)?.remove();
    }
  }
}

/**
 * Upgrade what `root` holds: formulas always, diagrams only in finished text
 * (a half-written diagram is not a diagram yet).
 */
export function enhance(root: HTMLElement, live: boolean) {
  const formulas = [...root.querySelectorAll<HTMLElement>(".math[data-tex]:not([data-done])")];
  for (const node of formulas) node.dataset.done = "1";
  if (formulas.length) void typeset(formulas);
  if (live) return;
  const figures = [...root.querySelectorAll<HTMLElement>("figure[data-diagram]:not([data-done])")];
  for (const figure of figures) figure.dataset.done = "1";
  if (figures.length) void draw(figures);
}
