import { Box } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Sandbox } from "../Sandbox";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Sandbox" }, { title: "沙箱" });

export const section: SectionDef = {
  id: "sandbox",
  group: "koder",
  order: 40,
  label: () => m("title"),
  icon: Box,
  render: (context) => <Sandbox cwd={context.cwd} home={context.home} />,
};
