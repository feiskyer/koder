import { useCallback, useEffect, useState } from "react";
import { api } from "../core/api";
import { navigate, sessionPath, useRoute } from "../core/router";
import { store, useStore } from "../core/store";
import type { Bootstrap } from "../core/types";
import { useLang } from "../i18n";
import { NewSession } from "./NewSession";
import { Palette } from "./Palette";
import { Shortcuts } from "./Shortcuts";
import { SessionView } from "./SessionView";
import { Settings } from "./Settings";
import { Sidebar } from "./Sidebar";
import { Welcome } from "./Welcome";

export function App() {
  useLang(); // Re-render every label when the language changes.
  const route = useRoute();
  const current = route.page === "session" ? route.id : null;
  const [boot, setBoot] = useState<Bootstrap | null>(null);
  const [dialog, setDialog] = useState<"new" | "palette" | "shortcuts" | null>(null);
  const waiting = useStore((s) => s.index.filter((item) => item.state === "needs_input").length);
  const [project, setProject] = useState<string | null>(null);
  const [navOpen, setNavOpen] = useState(false);

  useEffect(() => {
    void api.bootstrap().then((value) => {
      setBoot(value);
      setProject((chosen) => chosen ?? value.cwd);
    });
    void store.refreshIndex();
    store.onRedirect = (_from, to) => {
      void store.refreshIndex();
      navigate(sessionPath(to));
    };
  }, []);

  const start = useCallback(
    async (text: string, options: Record<string, unknown> = {}) => {
      const created = await api.create({ cwd: project ?? boot?.cwd, ...options });
      store.watch(created.id);
      navigate(sessionPath(created.id));
      if (text.trim()) await api.submit(created.id, text);
      void store.refreshIndex();
    },
    [project, boot],
  );

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const mod = event.metaKey || event.ctrlKey;
      if (mod && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setDialog((open) => (open === "palette" ? null : "palette"));
      }
      if (mod && event.key === ",") {
        event.preventDefault();
        navigate("/settings");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // The tab title says when a session is waiting for a decision.
  useEffect(() => {
    document.title = waiting ? `(${waiting}) Koder` : "Koder";
  }, [waiting]);

  const showShortcuts = useCallback(() => setDialog("shortcuts"), []);

  return (
    <div className="app" data-nav={navOpen ? "open" : undefined}>
      <Sidebar
        current={current}
        home={boot?.home}
        onNew={() => {
          setNavOpen(false);
          navigate("/");
        }}
        onOpen={(id) => {
          setNavOpen(false);
          navigate(sessionPath(id));
        }}
        onSettings={() => {
          setNavOpen(false);
          navigate("/settings");
        }}
        settingsOpen={route.page === "settings"}
      />
      <button className="scrim" aria-hidden tabIndex={-1} onClick={() => setNavOpen(false)} />
      {route.page === "settings" ? (
        <Settings version={boot?.version} cwd={project ?? boot?.cwd} onNav={() => setNavOpen(true)} />
      ) : current ? (
        <SessionView
          key={current}
          id={current}
          home={boot?.home}
          onNav={() => setNavOpen(true)}
          onGone={() => navigate("/", true)}
          onShortcuts={showShortcuts}
        />
      ) : (
        <Welcome
          project={project ?? boot?.cwd ?? ""}
          home={boot?.home}
          onNav={() => setNavOpen(true)}
          onPickProject={() => setDialog("new")}
          onStart={start}
        />
      )}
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
