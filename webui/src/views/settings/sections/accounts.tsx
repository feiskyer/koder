import { KeyRound } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Accounts } from "../Accounts";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Accounts" }, { title: "账号与保险库" });

export const section: SectionDef = {
  id: "accounts",
  group: "koder",
  order: 25,
  label: () => m("title"),
  icon: KeyRound,
  render: (context) => <Accounts home={context.home} />,
};
