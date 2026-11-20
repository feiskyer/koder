import { useEffect, useRef } from "react";
import { t, type MessageKey } from "../i18n";

const ROWS: [string[], MessageKey][] = [
  [["enter"], "shortcuts.send"],
  [["shift", "enter"], "shortcuts.newline"],
  [["esc"], "shortcuts.interrupt"],
  [["↑", "↓"], "shortcuts.history"],
  [["tab"], "shortcuts.accept"],
  [["/", "@", "!"], "shortcuts.prefixes"],
  [["y", "s", "a", "n"], "shortcuts.answer"],
  [["⌘", "K"], "shortcuts.palette"],
  [["⌘", ","], "shortcuts.settings"],
  [["?"], "shortcuts.help"],
];

export function Shortcuts({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => dialog.current?.showModal(), []);
  return (
    <dialog ref={dialog} className="dialog" onClose={onClose} aria-label={t("shortcuts.title")}>
      <header>
        <h2>{t("shortcuts.title")}</h2>
      </header>
      <dl className="shortcuts">
        {ROWS.map(([keys, label]) => (
          <div key={label}>
            <dt>
              {keys.map((key) => (
                <kbd key={key}>{key}</kbd>
              ))}
            </dt>
            <dd>{t(label)}</dd>
          </div>
        ))}
      </dl>
      <footer>
        <button className="btn btn-primary" autoFocus onClick={onClose}>
          {t("settings.close")}
        </button>
      </footer>
    </dialog>
  );
}
