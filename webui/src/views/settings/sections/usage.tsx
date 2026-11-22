import { BarChart3 } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Usage } from "../Usage";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Usage" }, { title: "用量" });

export const section: SectionDef = {
  id: "usage",
  group: "system",
  order: 10,
  label: () => m("title"),
  icon: BarChart3,
  render: () => <Usage />,
};
