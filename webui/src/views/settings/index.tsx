// Settings: a list of sections on the left, one page on the right. Each
// section is addressable (`/settings/models`) so a link can point at it.

import { Menu } from "lucide-react";
import { navigate } from "../../core/router";
import { defineMessages, t, useLang } from "../../i18n";
import { ConfigProvider } from "./config";
import type { SectionDef, SectionGroup, SettingsContext } from "./section";
import "../../styles/settings.css";

const m = defineMessages(
  {
    koder: "Koder",
    extend: "Extensions",
    client: "This client",
    system: "System",
    sections: "Settings sections",
  },
  {
    koder: "Koder",
    extend: "扩展",
    client: "此客户端",
    system: "系统",
    sections: "设置分区",
  },
);

const GROUPS: SectionGroup[] = ["koder", "extend", "client", "system"];

const modules = import.meta.glob<{ section: SectionDef }>("./sections/*.tsx", { eager: true });

export const SECTIONS: SectionDef[] = Object.values(modules)
  .map((module) => module.section)
  .filter(Boolean)
  .sort((a, b) => GROUPS.indexOf(a.group) - GROUPS.indexOf(b.group) || a.order - b.order);

export const settingsPath = (section?: string) => (section ? `/settings/${section}` : "/settings");

interface Props extends SettingsContext {
  section?: string;
  onNav: () => void;
}

export function SettingsView({ section, onNav, ...context }: Props) {
  useLang();
  const active = SECTIONS.find((item) => item.id === section) ?? SECTIONS[0];
  const page = active.render(context);
  return (
    <main className="main settings-page">
      <header className="topbar">
        <button className="icon-btn nav-toggle" onClick={onNav} aria-label={t("app.name")}>
          <Menu size={17} strokeWidth={1.75} />
        </button>
        <h1>{t("settings.title")}</h1>
        <span className="spacer" />
        {context.version && <span className="mono crumb">{t("settings.version", { version: context.version })}</span>}
      </header>
      <div className="settings-body">
        <nav className="settings-nav" aria-label={m("sections")}>
          {GROUPS.map((group) => {
            const items = SECTIONS.filter((item) => item.group === group);
            if (!items.length) return null;
            return (
              <div key={group} role="group" aria-label={m(group)}>
                <p>{m(group)}</p>
                {items.map((item) => (
                  <a
                    key={item.id}
                    href={settingsPath(item.id)}
                    aria-current={item.id === active.id ? "page" : undefined}
                    onClick={(event) => {
                      if (event.metaKey || event.ctrlKey || event.shiftKey) return;
                      event.preventDefault();
                      navigate(settingsPath(item.id));
                    }}
                  >
                    <item.icon size={15} strokeWidth={1.75} aria-hidden />
                    <span>{item.label()}</span>
                  </a>
                ))}
              </div>
            );
          })}
        </nav>
        <div className="settings-content" key={active.id}>
          {active.config ? <ConfigProvider>{page}</ConfigProvider> : page}
        </div>
      </div>
    </main>
  );
}
