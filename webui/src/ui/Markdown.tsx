import { createContext, memo, useContext, useEffect, useMemo, useRef, type MouseEvent } from "react";
import { enhance } from "../core/enhance";
import { renderMarkdown } from "../core/markdown";
import { t } from "../i18n";

/** Provided by SessionView so clicking a `path:line` reference jumps to the Files pane. */
export const FileOpenContext = createContext<((path: string, line?: number) => void) | null>(null);

const Block = memo(function Block({ html }: { html: string }) {
  return <div className="md-block" dangerouslySetInnerHTML={{ __html: html }} />;
});

/** Model prose. `live` marks text still being written. */
export const Markdown = memo(function Markdown({ source, live = false }: { source: string; live?: boolean }) {
  const blocks = useMemo(() => renderMarkdown(source), [source]);
  const root = useRef<HTMLDivElement>(null);
  const openFile = useContext(FileOpenContext);
  useEffect(() => {
    if (root.current) enhance(root.current, live);
  });

  const handleClick = (event: MouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    const copy = target.closest<HTMLButtonElement>("[data-copy]");
    if (copy) {
      const code = copy.parentElement?.querySelector("pre")?.textContent ?? "";
      void navigator.clipboard?.writeText(code).then(() => {
        copy.dataset.done = "1";
        window.setTimeout(() => delete copy.dataset.done, 1400);
      });
      return;
    }
    const fileRef = target.closest<HTMLElement>("[data-file-ref]");
    if (fileRef && openFile) {
      const path = fileRef.dataset.fileRef;
      const rawLine = fileRef.dataset.fileLine;
      const line = rawLine ? Number(rawLine) : undefined;
      if (path) {
        event.preventDefault();
        openFile(path, Number.isFinite(line) ? line : undefined);
      }
    }
  };

  return (
    <div
      ref={root}
      className="md"
      onClick={handleClick}
      style={{ "--copy": `"${t("block.copy")}"`, "--copied": `"${t("block.copied")}"` } as never}
    >
      {blocks.map((block) => (
        <Block key={block.key} html={block.html} />
      ))}
    </div>
  );
});
