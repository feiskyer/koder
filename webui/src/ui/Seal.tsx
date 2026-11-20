// The seal is the interface's one mark: the brand, and the record of a decision.

interface SealProps {
  size?: number;
  /** `mark` is the brand seal; the others are impressions left by a decision. */
  variant?: "mark" | "allow" | "session" | "always" | "deny" | "empty";
  title?: string;
}

const GLYPH: Record<string, string> = {
  // K, cut into the seal.
  mark: "M11 8.5v15M21.5 8.5l-8 7.5 8.5 7.5",
  allow: "M9.5 16.5l4.5 4.5 8.5-10",
  session: "M9 12h14M9 20h14M16 8v16",
  always: "M9.5 10.5h13v11h-13zM9.5 16h13",
  deny: "M10.5 10.5l11 11M21.5 10.5l-11 11",
};

export function Seal({ size = 20, variant = "mark", title }: SealProps) {
  const empty = variant === "empty";
  return (
    <svg
      className={`seal seal-${variant}`}
      width={size}
      height={size}
      viewBox="0 0 32 32"
      role={title ? "img" : undefined}
      aria-label={title}
      aria-hidden={title ? undefined : true}
    >
      <rect
        x="2.5"
        y="2.5"
        width="27"
        height="27"
        rx="3"
        fill={empty ? "none" : "var(--seal-fill, var(--cinnabar))"}
        stroke={empty ? "var(--cinnabar)" : "none"}
        strokeWidth={empty ? 1.5 : 0}
        strokeDasharray={empty ? "4 3" : undefined}
      />
      {!empty && (
        <path
          d={GLYPH[variant]}
          fill="none"
          stroke="var(--on-cinnabar)"
          strokeWidth={variant === "mark" ? 3.2 : 2.6}
          strokeLinecap="square"
          strokeLinejoin="miter"
        />
      )}
    </svg>
  );
}
