import { SquareTerminal } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Console } from "../Console";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Console" }, { title: "控制台" });

export const section: SectionDef = {
  id: "console",
  group: "system",
  order: 90,
  label: () => m("title"),
  icon: SquareTerminal,
  render: (context) => <Console cwd={context.cwd} />,
};
