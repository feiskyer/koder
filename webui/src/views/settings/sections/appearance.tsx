import { Palette } from "lucide-react";
import { Appearance } from "../Appearance";
import { pageTitle } from "../pages";
import type { SectionDef } from "../section";

export const section: SectionDef = {
  id: "appearance",
  group: "client",
  order: 10,
  label: pageTitle.appearance,
  icon: Palette,
  config: false,
  render: () => <Appearance />,
};
