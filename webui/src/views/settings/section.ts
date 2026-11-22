// What a settings section is. Every file in `sections/` exports one as
// `section`; the shell lists them by group and order.

import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";

export interface SettingsContext {
  /** The project the pages are about (project-scoped settings). */
  cwd?: string;
  home?: string;
  version?: string;
}

export type SectionGroup = "koder" | "extend" | "client" | "system";

export interface SectionDef {
  /** Lower-case letters and dashes; the page is served at `/settings/<id>`. */
  id: string;
  group: SectionGroup;
  /** Position inside the group, ascending. */
  order: number;
  label: () => string;
  icon: LucideIcon;
  /** The page uses `useConfig()`, so it is wrapped in a `ConfigProvider`. */
  config?: boolean;
  render: (context: SettingsContext) => ReactNode;
}
