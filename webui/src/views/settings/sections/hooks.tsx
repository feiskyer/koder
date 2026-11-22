import { Webhook } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Hooks } from "../Hooks";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Hooks" }, { title: "钩子" });

export const section: SectionDef = {
  id: "hooks",
  group: "extend",
  order: 50,
  label: () => m("title"),
  icon: Webhook,
  render: (context) => <Hooks cwd={context.cwd} home={context.home} />,
};
