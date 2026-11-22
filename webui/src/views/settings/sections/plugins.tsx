import { Puzzle } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Plugins } from "../Plugins";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Plugins" }, { title: "插件" });

export const section: SectionDef = {
  id: "plugins",
  group: "extend",
  order: 20,
  label: () => m("title"),
  icon: Puzzle,
  render: (context) => <Plugins cwd={context.cwd} home={context.home} />,
};
