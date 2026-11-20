import { memo } from "react";
import { parseAnsi } from "../core/ansi";

export const Ansi = memo(function Ansi({ source }: { source: string }) {
  return (
    <>
      {parseAnsi(source).map((span, index) =>
        span.className ? (
          <span key={index} className={span.className}>
            {span.text}
          </span>
        ) : (
          span.text
        ),
      )}
    </>
  );
});
