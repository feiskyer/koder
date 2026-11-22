import { BookOpen } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Memory } from "../Memory";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Memory" }, { title: "记忆与指令" });

export const section: SectionDef = {
  id: "memory",
  group: "koder",
  order: 55,
  label: () => m("title"),
  icon: BookOpen,
  config: true,
  render: (context) => <Memory cwd={context.cwd} home={context.home} />,
};
