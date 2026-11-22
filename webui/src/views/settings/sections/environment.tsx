import { Variable } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Environment } from "../Environment";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Environment" }, { title: "环境变量" });

export const section: SectionDef = {
  id: "environment",
  group: "system",
  order: 30,
  label: () => m("title"),
  icon: Variable,
  render: () => <Environment />,
};
