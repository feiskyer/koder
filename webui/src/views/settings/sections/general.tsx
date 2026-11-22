import { SlidersHorizontal } from "lucide-react";
import { General, pageTitle } from "../pages";
import type { SectionDef } from "../section";

export const section: SectionDef = {
  id: "general",
  group: "koder",
  order: 10,
  label: pageTitle.general,
  icon: SlidersHorizontal,
  config: true,
  render: () => <General />,
};
