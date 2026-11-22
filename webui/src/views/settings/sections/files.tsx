import { FileCode2 } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Files } from "../Files";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Files" }, { title: "文件" });

export const section: SectionDef = {
  id: "files",
  group: "system",
  order: 50,
  label: () => m("title"),
  icon: FileCode2,
  render: (context) => <Files cwd={context.cwd} home={context.home} />,
};
