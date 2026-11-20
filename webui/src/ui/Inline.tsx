import type { ReactNode } from "react";

/** Runtime labels quote identifiers in backticks; set those parts as code. */
export function inlineCode(text: string): ReactNode[] {
  return text
    .split("`")
    .map((part, index) => (index % 2 ? <code key={index}>{part}</code> : part));
}

/** A path that keeps its tail when it does not fit. */
export function TailPath({ path, className = "" }: { path: string; className?: string }) {
  return (
    <span className={`tail-path mono ${className}`} title={path}>
      <bdo dir="ltr">{path}</bdo>
    </span>
  );
}
