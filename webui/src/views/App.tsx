import { lazy, Suspense, useCallback, useEffect, useRef, useState, type ComponentType } from "react";
import { api, type ImageUpload } from "../core/api";
import { installShortcuts, useCommand } from "../core/commands";
import { watchSessions } from "../core/notify";
import { navigate, sessionPath, useRoute } from "../core/router";
import { loadPrefs } from "../core/prefs";
import { store, useStore } from "../core/store";
import type { Bootstrap } from "../core/types";
import { defineMessages, useLang } from "../i18n";
import { Toasts } from "../ui/form";
import { NewSession } from "./NewSession";
import { Palette } from "./Palette";
import { Shortcuts } from "./Shortcuts";
import { SessionView } from "./SessionView";
import { SettingsView } from "./settings";
import { Sidebar } from "./Sidebar";
import { Welcome } from "./Welcome";
import { Inbox } from "./inbox/Inbox";

const m = defineMessages(
  {
    done: "Finished",
    waiting: "Waiting for you",
    noAutomations: "Automations are not part of this build.",
  },
  {
    done: "已完成",
    waiting: "等你处理",
    noAutomations: "此版本不包含自动化功能。",
  },
);

interface AutomationsProps {
  cwd?: string;
  onNav: () => void;
}

// The automations page ships as its own module and loads when first opened.
const automationModules = import.meta.glob<Record<string, ComponentType<AutomationsProps>>>(
  "./automations/Automations.tsx",
);
const loadAutomations = automationModules["./automations/Automations.tsx"];
const Automations = loadAutomations
  ? lazy(() => loadAutomations().then((module) => ({ default: module.Automations })))
  : null;

export function App() {
  useLang(); // Re-render every label when the language changes.
  const route = useRoute();
  const current = route.page === "session" ? route.id : null;
  const [boot, setBoot] = useState<Bootstrap | null>(null);
  const [dialog, setDialog] = useState<"new" | "palette" | "shortcuts" | null>(null);
  const waiting = useStore((s) => s.index.filter((item) => item.state === "needs_input").length);
  const [project, setProject] = useState<string | null>(null);
  const [navOpen, setNavOpen] = useState(false);
  const [navHidden, setNavHidden] = useState(false);

  useEffect(() => {
    void api.bootstrap().then((value) => {
      setBoot(value);
      setProject((chosen) => chosen ?? value.cwd);
    });
    void store.refreshIndex();
    void loadPrefs();
    store.onRedirect = (_from, to) => {
      void store.refreshIndex();
      navigate(sessionPath(to));
    };
  }, []);

  const start = useCallback(
    async (
      text: string,
      options: Record<string, unknown> = {},
      images: ImageUpload[] = [],
      files: ImageUpload[] = [],
    ) => {
      const created = await api.create({ cwd: project ?? boot?.cwd, ...options });
      store.watch(created.id);
      navigate(sessionPath(created.id));
      if (text.trim()) await api.submit(created.id, text, images, files);
      void store.refreshIndex();
    },
    [project, boot],
  );

  const viewing = useRef<string | null>(null);
  viewing.current = current;
  useEffect(() => {
    installShortcuts();
    return watchSessions(
      () => ({
        done: (title) => ({ title: m("done"), body: title }),
        waiting: (title) => ({ title: m("waiting"), body: title }),
      }),
      () => viewing.current,
    );
  }, []);

  const sessions = useStore((s) => s.index);
  const library = useStore((s) => s.library);
  const step = (by: number) => {
    const listed = sessions.filter((item) => !library[item.id]?.archived);
    if (!listed.length) return;
    const at = listed.findIndex((item) => item.id === current);
    const next = listed[(at + by + listed.length) % listed.length];
    navigate(sessionPath(next.id));
  };
  useCommand("palette", () => setDialog((open) => (open === "palette" ? null : "palette")));
  useCommand("settings", () => navigate("/settings"));
  useCommand("newSession", () => navigate("/"));
  useCommand("toggleSidebar", () => setNavHidden((hidden) => !hidden));
  useCommand("shortcuts", () => setDialog("shortcuts"));
  useCommand("nextSession", () => step(1));
  useCommand("previousSession", () => step(-1));

  // The tab title says when a session is waiting for a decision.
  useEffect(() => {
    document.title = waiting ? `(${waiting}) Koder` : "Koder";
  }, [waiting]);

  const showShortcuts = useCallback(() => setDialog("shortcuts"), []);

  return (
    <div className="app" data-nav={navOpen ? "open" : undefined} data-sidebar={navHidden ? "hidden" : undefined}>
      <Sidebar
        current={current}
        home={boot?.home}
        onCollapse={() => setNavHidden(true)}
        onNew={(folder) => {
          setNavOpen(false);
          if (folder) setProject(folder);
          navigate("/");
        }}
        onOpen={(id) => {
          setNavOpen(false);
          navigate(sessionPath(id));
        }}
        onInbox={() => {
          setNavOpen(false);
          navigate("/inbox");
        }}
        onSettings={() => {
          setNavOpen(false);
          navigate("/settings");
        }}
        onAutomations={() => {
          setNavOpen(false);
          navigate("/automations");
        }}
        inboxOpen={route.page === "inbox"}
        settingsOpen={route.page === "settings"}
        automationsOpen={route.page === "automations"}
      />
      <button className="scrim" aria-hidden tabIndex={-1} onClick={() => setNavOpen(false)} />
      {route.page === "settings" ? (
        <SettingsView
          section={route.section}
          version={boot?.version}
          home={boot?.home}
          cwd={project ?? boot?.cwd}
          onNav={() => setNavOpen(true)}
        />
      ) : route.page === "inbox" ? (
        <Inbox
          onNav={() => setNavOpen(true)}
          onOpen={(id) => navigate(sessionPath(id))}
          onAutomations={() => navigate("/automations")}
        />
      ) : route.page === "automations" ? (
        Automations ? (
          <Suspense fallback={<main className="main" />}>
            <Automations cwd={project ?? boot?.cwd} onNav={() => setNavOpen(true)} />
          </Suspense>
        ) : (
          <main className="main">
            <p className="center-note">{m("noAutomations")}</p>
          </main>
        )
      ) : current ? (
        <SessionView
          key={current}
          id={current}
          home={boot?.home}
          onNav={() => setNavOpen(true)}
          onGone={() => navigate("/", true)}
          onOpen={(session) => navigate(sessionPath(session))}
          onShortcuts={showShortcuts}
        />
      ) : (
        <Welcome
          project={project ?? boot?.cwd ?? ""}
          home={boot?.home}
          onNav={() => setNavOpen(true)}
          onPickProject={() => setDialog("new")}
          onProject={setProject}
          onStart={start}
        />
      )}
      <Toasts />
      {dialog === "palette" && (
        <Palette current={current} onClose={() => setDialog(null)} onShortcuts={showShortcuts} />
      )}
      {dialog === "shortcuts" && <Shortcuts onClose={() => setDialog(null)} />}
      {dialog === "new" && (
        <NewSession
          initial={project ?? boot?.cwd ?? ""}
          home={boot?.home}
          onClose={() => setDialog(null)}
          onPick={(path) => {
            setProject(path);
            setDialog(null);
          }}
        />
      )}
    </div>
  );
}
