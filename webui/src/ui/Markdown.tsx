import { memo, useEffect, useMemo, useRef, type MouseEvent } from "react";
import { enhance } from "../core/enhance";
import { renderMarkdown } from "../core/markdown";
import { t } from "../i18n";

const Block = memo(function Block({ html }: { html: string }) {
  return <div className="md-block" dangerouslySetInnerHTML={{ __html: html }} />;
});

function copyCode(event: MouseEvent<HTMLDivElement>) {
  const button = (event.target as HTMLElement).closest<HTMLButtonElement>("[data-copy]");
  if (!button) return;
  const code = button.parentElement?.querySelector("pre")?.textContent ?? "";
  void navigator.clipboard?.writeText(code).then(() => {
    button.dataset.done = "1";
    window.setTimeout(() => delete button.dataset.done, 1400);
  });
}

/** Model prose. `live` marks text still being written. */
export const Markdown = memo(function Markdown({ source, live = false }: { source: string; live?: boolean }) {
  const blocks = useMemo(() => renderMarkdown(source), [source]);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (root.current) enhance(root.current, live);
  });
  return (
    <div
      ref={root}
      className="md"
      onClick={copyCode}
      style={{ "--copy": `"${t("block.copy")}"`, "--copied": `"${t("block.copied")}"` } as never}
    >
      {blocks.map((block) => (
        <Block key={block.key} html={block.html} />
      ))}
    </div>
  );
});
