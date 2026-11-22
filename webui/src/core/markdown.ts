// Model prose as sanitized HTML. Finished blocks are cached by source so a
// streaming answer only re-renders its last block.

import DOMPurify from "dompurify";
import hljs from "highlight.js/lib/common";
import { marked, type Tokens } from "marked";

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

const renderer = new marked.Renderer();

renderer.code = ({ text, lang }: Tokens.Code) => {
  const language = (lang ?? "").trim().split(/\s+/)[0];
  let body: string;
  try {
    body =
      language && hljs.getLanguage(language)
        ? hljs.highlight(text, { language, ignoreIllegals: true }).value
        : escapeHtml(text);
  } catch {
    body = escapeHtml(text);
  }
  const label = language ? `<span class="code-lang">${escapeHtml(language)}</span>` : "";
  // A diagram is drawn from its source once the answer is complete.
  const diagram = language === "mermaid" ? " data-diagram" : "";
  return `<figure class="code"${diagram}>${label}<button class="code-copy" type="button" data-copy></button><pre><code>${body}</code></pre></figure>`;
};

renderer.link = ({ href, text }: Tokens.Link) =>
  `<a href="${escapeHtml(href)}" target="_blank" rel="noreferrer noopener">${text}</a>`;

renderer.table = function (token: Tokens.Table) {
  const cell = (c: Tokens.TableCell, tag: string) =>
    `<${tag}${c.align ? ` style="text-align:${c.align}"` : ""}>${this.parser.parseInline(c.tokens)}</${tag}>`;
  const head = token.header.map((c) => cell(c, "th")).join("");
  const rows = token.rows.map((r) => `<tr>${r.map((c) => cell(c, "td")).join("")}</tr>`).join("");
  return `<div class="table-scroll"><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
};

// Mathematics is left as its source here and typeset after the block is in
// the page, so the typesetter loads only for answers that contain any.
const mathBlock = {
  name: "mathBlock",
  level: "block" as const,
  start: (source: string) => source.match(/\$\$|\\\[/)?.index,
  tokenizer(source: string) {
    const match =
      /^\$\$([\s\S]+?)\$\$(?:\n|$)/.exec(source) ?? /^\\\[([\s\S]+?)\\\](?:\n|$)/.exec(source);
    return match ? { type: "mathBlock", raw: match[0], text: match[1].trim() } : undefined;
  },
  renderer: (token: { text: string }) =>
    `<div class="math" data-tex="${escapeHtml(token.text)}" data-display="1">${escapeHtml(token.text)}</div>`,
};

const mathInline = {
  name: "mathInline",
  level: "inline" as const,
  start(source: string) {
    const at = source.search(/\$|\\\(/);
    return at < 0 ? undefined : at;
  },
  tokenizer(source: string) {
    // `$x$` only when the dollars hug the formula, so prices and shell
    // variables in prose are left alone.
    const match =
      /^\$(?!\s)((?:\\.|[^$\\\n])+?)(?<!\s)\$(?![\d\w])/.exec(source) ?? /^\\\(([\s\S]+?)\\\)/.exec(source);
    return match ? { type: "mathInline", raw: match[0], text: match[1] } : undefined;
  },
  renderer: (token: { text: string }) =>
    `<span class="math" data-tex="${escapeHtml(token.text)}">${escapeHtml(token.text)}</span>`,
};

marked.use({ gfm: true, breaks: false, renderer, extensions: [mathBlock, mathInline] });

const cache = new Map<string, string>();
const CACHE_LIMIT = 2000;

function renderBlock(raw: string): string {
  const cached = cache.get(raw);
  if (cached !== undefined) return cached;
  const html = DOMPurify.sanitize(marked.parse(raw, { async: false }) as string, {
    ADD_ATTR: ["target", "data-copy", "data-diagram", "data-tex", "data-display"],
  });
  if (cache.size >= CACHE_LIMIT) cache.delete(cache.keys().next().value!);
  cache.set(raw, html);
  return html;
}

export interface RenderedBlock {
  key: string;
  html: string;
}

/** Top-level blocks of `source`; every block but the last is stable while streaming. */
export function renderMarkdown(source: string): RenderedBlock[] {
  const blocks: RenderedBlock[] = [];
  let index = 0;
  for (const token of marked.lexer(source)) {
    if (token.type === "space") continue;
    blocks.push({ key: `${index}:${token.raw.length}`, html: renderBlock(token.raw) });
    index += 1;
  }
  return blocks;
}

export function highlight(code: string, language: string): string {
  try {
    if (language && hljs.getLanguage(language)) {
      return hljs.highlight(code, { language, ignoreIllegals: true }).value;
    }
  } catch {
    /* fall through to plain text */
  }
  return escapeHtml(code);
}

const EXTENSIONS: Record<string, string> = {
  py: "python", ts: "typescript", tsx: "typescript", js: "javascript", jsx: "javascript",
  rs: "rust", go: "go", rb: "ruby", java: "java", kt: "kotlin", swift: "swift", c: "c",
  h: "c", cpp: "cpp", cs: "csharp", php: "php", sh: "bash", bash: "bash", zsh: "bash",
  json: "json", yaml: "yaml", yml: "yaml", toml: "ini", md: "markdown", html: "xml",
  xml: "xml", css: "css", scss: "scss", sql: "sql", lua: "lua", diff: "diff",
};

export function languageOf(path: string): string {
  return EXTENSIONS[path.split(".").pop()?.toLowerCase() ?? ""] ?? "";
}
