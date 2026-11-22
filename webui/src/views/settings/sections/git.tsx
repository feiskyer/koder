import { GitBranch } from "lucide-react";
import { defineMessages } from "../../../i18n";
import { GitWorktrees } from "../GitWorktrees";
import type { SectionDef } from "../section";

const m = defineMessages({ title: "Git & Worktrees" }, { title: "Git 与工作树" });

export const section: SectionDef = {
  id: "git",
  group: "koder",
  order: 60,
  label: () => m("title"),
  icon: GitBranch,
  render: (context) => <GitWorktrees cwd={context.cwd} home={context.home} />,
};
