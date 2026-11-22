import { Bot } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Agents } from "../Agents";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Agents" }, { title: "代理" });

export const section: SectionDef = {
  id: "agents",
  group: "extend",
  order: 40,
  label: () => m("title"),
  icon: Bot,
  render: (context) => <Agents cwd={context.cwd} home={context.home} />,
};
