import { Plug } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { Mcp } from "../Mcp";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "MCP servers" }, { title: "MCP 服务器" });

export const section: SectionDef = {
  id: "mcp-servers",
  group: "extend",
  order: 10,
  label: () => m("title"),
  icon: Plug,
  render: (context) => <Mcp cwd={context.cwd} home={context.home} />,
};
