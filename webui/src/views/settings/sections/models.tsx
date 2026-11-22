import { Cpu } from "lucide-react";
import { Models, pageTitle } from "../pages";
import type { SectionDef } from "../section";

export const section: SectionDef = {
  id: "models",
  group: "koder",
  order: 20,
  label: pageTitle.models,
  icon: Cpu,
  config: true,
  render: () => <Models />,
};
