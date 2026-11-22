import { Stethoscope } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Diagnostics } from "../Diagnostics";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Diagnostics" }, { title: "诊断" });

export const section: SectionDef = {
  id: "diagnostics",
  group: "system",
  order: 40,
  label: () => m("title"),
  icon: Stethoscope,
  render: (context) => <Diagnostics home={context.home} />,
};
