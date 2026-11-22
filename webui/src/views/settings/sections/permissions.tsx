import { ShieldCheck } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Permissions } from "../Permissions";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Permissions" }, { title: "权限" });

export const section: SectionDef = {
  id: "permissions",
  group: "koder",
  order: 30,
  label: () => m("title"),
  icon: ShieldCheck,
  config: true,
  render: (context) => <Permissions cwd={context.cwd} home={context.home} />,
};
