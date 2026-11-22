import { Wrench } from "lucide-react";
import { OtherKeys, pageTitle } from "../pages";
import type { SectionDef } from "../section";

export const section: SectionDef = {
  id: "other",
  group: "system",
  order: 80,
  label: pageTitle.other,
  icon: Wrench,
  config: true,
  render: () => <OtherKeys />,
};
