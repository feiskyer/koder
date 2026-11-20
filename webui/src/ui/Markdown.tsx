import { memo, useMemo, type MouseEvent } from "react";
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

export const Markdown = memo(function Markdown({ source }: { source: string }) {
  const blocks = useMemo(() => renderMarkdown(source), [source]);
  return (
    <div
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
