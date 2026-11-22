import { Archive } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { ArchivedSessions } from "../ArchivedSessions";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Archived sessions" }, { title: "已归档会话" });

export const section: SectionDef = {
  id: "archived",
  group: "client",
  order: 40,
  label: () => m("title"),
  icon: Archive,
  render: (context) => <ArchivedSessions home={context.home} />,
};
