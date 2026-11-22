import { BookOpen } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Skills } from "../Skills";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Skills" }, { title: "技能" });

export const section: SectionDef = {
  id: "skills",
  group: "extend",
  order: 30,
  label: () => m("title"),
  icon: BookOpen,
  config: true,
  render: (context) => <Skills cwd={context.cwd} home={context.home} />,
};
