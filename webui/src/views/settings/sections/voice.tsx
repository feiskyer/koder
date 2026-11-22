import { Mic } from "lucide-react";
import { Voice, pageTitle } from "../pages";
import type { SectionDef } from "../section";

export const section: SectionDef = {
  id: "voice",
  group: "koder",
  order: 60,
  label: pageTitle.voice,
  icon: Mic,
  config: true,
  render: () => <Voice />,
};
