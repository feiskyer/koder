import { Feather } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Personalization } from "../Personalization";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Personalization" }, { title: "个性化" });

export const section: SectionDef = {
  id: "personalization",
  group: "koder",
  order: 50,
  label: () => m("title"),
  icon: Feather,
  render: (context) => <Personalization cwd={context.cwd} home={context.home} />,
};
