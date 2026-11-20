import { ArrowUp, Folder, FolderGit2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, type DirectoryListing } from "../core/api";
import { shortPath } from "../core/format";
import { t } from "../i18n";

interface Props {
  initial: string;
  home?: string;
  onClose: () => void;
  onPick: (path: string) => void;
}

export function NewSession({ initial, home, onClose, onPick }: Props) {
  const [listing, setListing] = useState<DirectoryListing | null>(null);
  const [error, setError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);

  const open = (path?: string) =>
    api
      .directory(path)
      .then((value) => (setListing(value), setError("")))
      .catch((failure) => setError((failure as Error).message));

  useEffect(() => {
    dialog.current?.showModal();
    void open(initial || undefined);
  }, []);

  return (
    <dialog ref={dialog} className="dialog" onClose={onClose} aria-label={t("new.project")}>
      <header>
        <h2>{t("new.project")}</h2>
        <span className="mono" title={listing?.path}>
          {shortPath(listing?.path, home)}
        </span>
      </header>
      {error && <p className="inline-error">{error}</p>}
      <ul className="folders">
        {listing?.parent && (
          <li>
            <button onClick={() => void open(listing.parent!)}>
              <ArrowUp size={15} strokeWidth={1.75} />
              {t("new.up")}
            </button>
          </li>
        )}
        {listing?.entries.map((entry) => (
          <li key={entry.path}>
            <button onClick={() => void open(entry.path)}>
              {entry.project ? (
                <FolderGit2 size={15} strokeWidth={1.75} />
              ) : (
                <Folder size={15} strokeWidth={1.75} />
              )}
              {entry.name}
            </button>
          </li>
        ))}
        {listing && listing.entries.length === 0 && <li className="quiet">{t("new.noFolders")}</li>}
      </ul>
      <footer>
        <button className="btn btn-quiet" onClick={onClose}>
          {t("new.cancel")}
        </button>
        <button className="btn btn-primary" disabled={!listing} onClick={() => listing && onPick(listing.path)}>
          {t("new.pick")}
        </button>
      </footer>
    </dialog>
  );
}
