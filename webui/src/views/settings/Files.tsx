// Raw configuration file editor (YAML/JSON with optimistic concurrency) and settings bundle export/import.

import { useEffect, useRef, useState } from "react";
import { ApiError, errorText, http } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import {
  Badge,
  Button,
  confirmAction,
  Dialog,
  Empty,
  Field,
  Page,
  Row,
  Section,
  Segmented,
  toast,
  useResource,
} from "../../ui/form";
import { inlineCode, TailPath } from "../../ui/Inline";
import "../../styles/settings-core.css";

const m = defineMessages(
  {
    title: "Files",
    lead: "Edit Koder's configuration files directly, repair damaged files, or export and import a settings bundle.",
    loadingFiles: "Listing configuration files…",
    loadingFile: "Reading file…",
    retry: "Try again",
    filesTitle: "Configuration files",
    filesNote: "Files are validated before saving. Managed policy is read-only.",
    pickerLabel: "Configuration files",
    user: "User",
    project: "Project",
    local: "Local",
    managed: "Managed",
    readonly: "read-only",
    missing: "not created",
    unsaved: "unsaved",
    save: "Save",
    revert: "Revert",
    reload: "Reload",
    reloadDisk: "Reload from disk",
    saved: "Saved {label}",
    discardConfirm: "Discard unsaved changes to {label}?",
    conflictTitle: "File changed on disk",
    conflictHint: "Another process or page modified this file after you opened it. Copy any edits you want to keep, then reload from disk.",
    newFileNote: "This file does not exist yet. Saving valid content will create it.",
    managedMissing: "No managed policy file exists on this machine.",
    editorLabel: "Raw file contents",
    editorStats: "{lines} lines · {bytes}",
    saveShortcut: "⌘/Ctrl+S to save",
    bundleTitle: "Settings bundle",
    bundleNote: "Export your settings to a single JSON archive, or preview and import one.",
    exportLabel: "Export bundle",
    exportHint: "Downloads a JSON file matching `koder config export`.",
    exportScope: "Export scope",
    exportAction: "Export JSON",
    exportedToast: "Exported {count} files",
    exportedWithSkipped: "Exported {count} files ({skipped} skipped)",
    importLabel: "Import bundle",
    importHint: "Preview every file change before writing anything to disk.",
    importAction: "Import bundle…",
    scopeAll: "All",
    scopeUser: "User",
    scopeProject: "Project",
    importDialogTitle: "Import settings bundle",
    importScope: "Scope to import",
    importSource: "Bundle JSON",
    importSourceHint: "Choose an exported `.json` bundle file or paste its JSON below.",
    uploadFile: "Choose JSON file…",
    loadedFile: "Loaded `{name}`",
    previewAction: "Preview import",
    applyActionInitial: "Import",
    applyAction: "Import {count} files",
    applyActionNone: "Nothing to import",
    cancel: "Cancel",
    invalidJson: "Bundle must be valid JSON.",
    invalidBundleObject: "Bundle must be a JSON object.",
    previewSummary: "{written} to write · {unchanged} unchanged",
    previewSummarySkipped: "{written} to write · {unchanged} unchanged · {skipped} skipped",
    previewNoChanges: "Every file in this bundle already matches what is on disk.",
    previewOmitted: "{count} additional files are not listed.",
    skippedTitle: "Skipped entries",
    state_new: "new",
    state_changed: "changed",
    state_unchanged: "unchanged",
    importedToast: "Imported {written} files",
    importedToastBackups: "Imported {written} files ({backups} backups saved)",
  },
  {
    title: "文件",
    lead: "直接编辑 Koder 的配置文件、修复损坏的文件，或导出与导入设置归档包。",
    loadingFiles: "正在列出配置文件…",
    loadingFile: "正在读取文件…",
    retry: "重试",
    filesTitle: "配置文件",
    filesNote: "保存前会校验格式与模式。受管策略为只读。",
    pickerLabel: "配置文件列表",
    user: "用户",
    project: "项目",
    local: "本地",
    managed: "受管",
    readonly: "只读",
    missing: "未创建",
    unsaved: "未保存",
    save: "保存",
    revert: "还原",
    reload: "重新加载",
    reloadDisk: "从磁盘重新加载",
    saved: "已保存 {label}",
    discardConfirm: "放弃对 {label} 的未保存修改吗？",
    conflictTitle: "磁盘上的文件已变更",
    conflictHint: "在你打开此文件后，其他进程或页面修改了它。请先复制需要保留的内容，再从磁盘重新加载。",
    newFileNote: "此文件尚未创建。保存有效内容后将自动创建。",
    managedMissing: "本机不存在受管策略文件。",
    editorLabel: "文件原始内容",
    editorStats: "{lines} 行 · {bytes}",
    saveShortcut: "⌘/Ctrl+S 保存",
    bundleTitle: "设置归档包",
    bundleNote: "将设置导出为单个 JSON 文件，或先预览变更再导入。",
    exportLabel: "导出归档包",
    exportHint: "下载与 `koder config export` 相同格式的 JSON 文件。",
    exportScope: "导出范围",
    exportAction: "导出 JSON",
    exportedToast: "已导出 {count} 个文件",
    exportedWithSkipped: "已导出 {count} 个文件（跳过 {skipped} 项）",
    importLabel: "导入归档包",
    importHint: "写入磁盘前会先预览每个文件的变更。",
    importAction: "导入归档包…",
    scopeAll: "全部",
    scopeUser: "用户",
    scopeProject: "项目",
    importDialogTitle: "导入设置归档包",
    importScope: "导入范围",
    importSource: "归档包 JSON",
    importSourceHint: "选择导出的 `.json` 归档文件，或在下方粘贴 JSON 内容。",
    uploadFile: "选择 JSON 文件…",
    loadedFile: "已载入 `{name}`",
    previewAction: "预览导入",
    applyActionInitial: "导入",
    applyAction: "导入 {count} 个文件",
    applyActionNone: "没有需要写入的更改",
    cancel: "取消",
    invalidJson: "归档包必须是有效的 JSON。",
    invalidBundleObject: "归档包必须是一个 JSON 对象。",
    previewSummary: "将写入 {written} 个 · 未变更 {unchanged} 个",
    previewSummarySkipped: "将写入 {written} 个 · 未变更 {unchanged} 个 · 跳过 {skipped} 项",
    previewNoChanges: "归档包中的文件与磁盘上的现有内容完全一致。",
    previewOmitted: "另有 {count} 个文件未列出。",
    skippedTitle: "已跳过的条目",
    state_new: "新建",
    state_changed: "修改",
    state_unchanged: "未变",
    importedToast: "已导入 {written} 个文件",
    importedToastBackups: "已导入 {written} 个文件（已保存 {backups} 份备份）",
  },
);

type RawFileScope = "user" | "project" | "local" | "managed";
type RawFileFormat = "yaml" | "json";
type BundleScope = "all" | "user" | "project";

interface RawFileSummary {
  id: string;
  label: string;
  scope: RawFileScope;
  path: string;
  exists: boolean;
  format: RawFileFormat;
  readonly: boolean;
}

interface RawFilesList {
  cwd: string;
  files: RawFileSummary[];
}

interface RawFileDocument extends RawFileSummary {
  text: string;
}

interface ExportBundleResponse {
  bundle: Record<string, unknown>;
  file_count: number;
  skipped: string[];
}

interface ImportPlanFile {
  role: string;
  scope: string;
  path: string;
  state: "new" | "changed" | "unchanged";
}

interface ImportBundleResponse {
  dry_run: boolean;
  written: number;
  unchanged: number;
  backups: string[];
  skipped: string[];
  files: ImportPlanFile[];
  files_omitted: number;
}

const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

const scopeLabel = (scope: RawFileScope) => m(scope);

function bundleScopeLabel(scope: BundleScope): string {
  if (scope === "user") return m("scopeUser");
  if (scope === "project") return m("scopeProject");
  return m("scopeAll");
}

function formatBytes(text: string): string {
  const size = new TextEncoder().encode(text).length;
  if (size < 1024) return `${size} B`;
  return `${(size / 1024).toFixed(1)} KB`;
}

function lineCount(text: string): number {
  if (!text) return 0;
  return text.split("\n").length;
}

function downloadJson(data: unknown, filename: string) {
  const blob = new Blob([JSON.stringify(data, null, 2) + "\n"], {
    type: "application/json;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function stateBadgeTone(state: ImportPlanFile["state"]): "live" | "warn" | "off" {
  if (state === "new") return "live";
  if (state === "changed") return "warn";
  return "off";
}

function stateLabel(state: ImportPlanFile["state"]): string {
  if (state === "new") return m("state_new");
  if (state === "changed") return m("state_changed");
  return m("state_unchanged");
}

function ImportBundleDialog({
  cwd,
  home,
  scopes,
  onClose,
  onImported,
}: {
  cwd?: string;
  home?: string;
  scopes: BundleScope[];
  onClose: () => void;
  onImported: (result: ImportBundleResponse) => void;
}) {
  useLang();
  const fileRef = useRef<HTMLInputElement>(null);
  const [scope, setScope] = useState<BundleScope>(scopes[0]);
  const [rawJson, setRawJson] = useState("");
  const [fileName, setFileName] = useState<string | null>(null);
  const [preview, setPreview] = useState<ImportBundleResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const parseBundle = (): Record<string, unknown> | null => {
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawJson);
    } catch {
      setError(m("invalidJson"));
      return null;
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      setError(m("invalidBundleObject"));
      return null;
    }
    return parsed as Record<string, unknown>;
  };

  const runPreview = async () => {
    setError(null);
    const bundle = parseBundle();
    if (!bundle) return;
    setBusy(true);
    try {
      const result = await http.post<ImportBundleResponse>("/api/rawfiles/import", {
        cwd,
        scope,
        bundle,
        dry_run: true,
      });
      setPreview(result);
    } catch (failure) {
      setPreview(null);
      setError(errorText(failure));
    } finally {
      setBusy(false);
    }
  };

  const applyImport = async () => {
    if (!preview || preview.written === 0) return;
    setError(null);
    const bundle = parseBundle();
    if (!bundle) return;
    setBusy(true);
    try {
      const result = await http.post<ImportBundleResponse>("/api/rawfiles/import", {
        cwd,
        scope,
        bundle,
        dry_run: false,
      });
      onImported(result);
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      title={m("importDialogTitle")}
      size="lg"
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button
            kind="plain"
            disabled={!rawJson.trim() || busy}
            busy={busy && !preview}
            onClick={runPreview}
          >
            {m("previewAction")}
          </Button>
          <Button
            kind="decide"
            disabled={!preview || preview.written === 0 || busy}
            busy={busy && Boolean(preview)}
            onClick={applyImport}
          >
            {preview
              ? preview.written > 0
                ? m("applyAction", { count: preview.written })
                : m("applyActionNone")
              : m("applyActionInitial")}
          </Button>
        </>
      }
    >
      {scopes.length > 1 && (
        <Field label={m("importScope")}>
          <Segmented<BundleScope>
            value={scope}
            label={m("importScope")}
            options={scopes.map((item) => ({ value: item, label: bundleScopeLabel(item) }))}
            onChange={(next) => {
              setScope(next);
              setPreview(null);
              setError(null);
            }}
          />
        </Field>
      )}

      <Field label={m("importSource")} hint={inlineCode(m("importSourceHint"))}>
        <div className="sc-inline">
          <input
            ref={fileRef}
            type="file"
            accept=".json,application/json"
            className="sc-hidden-input"
            onChange={async (event) => {
              const file = event.target.files?.[0];
              if (!file) return;
              const text = await file.text();
              setRawJson(text);
              setFileName(file.name);
              setPreview(null);
              setError(null);
              event.target.value = "";
            }}
          />
          <Button onClick={() => fileRef.current?.click()}>{m("uploadFile")}</Button>
          {fileName && <span className="sc-muted">{inlineCode(m("loadedFile", { name: fileName }))}</span>}
        </div>
        <textarea
          className="input textarea"
          data-mono
          rows={8}
          value={rawJson}
          placeholder='{ "version": 1, "files": [ ... ] }'
          aria-label={m("importSource")}
          spellCheck={false}
          onChange={(event) => {
            setRawJson(event.target.value);
            setPreview(null);
            setError(null);
          }}
        />
      </Field>

      {error && <p className="inline-error">{error}</p>}

      {preview && (
        <div className="sc-stack">
          <div className="sc-banner" data-tone={preview.written > 0 ? "live" : undefined}>
            <div className="sc-banner-head">
              <span>
                {preview.skipped.length > 0
                  ? m("previewSummarySkipped", {
                      written: preview.written,
                      unchanged: preview.unchanged,
                      skipped: preview.skipped.length,
                    })
                  : m("previewSummary", {
                      written: preview.written,
                      unchanged: preview.unchanged,
                    })}
              </span>
            </div>
            {preview.written === 0 && (
              <div className="sc-banner-body">{m("previewNoChanges")}</div>
            )}
          </div>

          {preview.files.length > 0 && (
            <div className="items">
              {preview.files.map((item, idx) => (
                <div className="item" key={`${item.role}:${item.path}:${idx}`}>
                  <div className="item-main">
                    <div className="item-title" data-mono>
                      <span title={item.path}>{tilde(item.path, home)}</span>
                    </div>
                    <div className="sc-meta-row">
                      <Badge>{item.role}</Badge>
                      <Badge tone="off">{item.scope}</Badge>
                    </div>
                  </div>
                  <div className="item-actions">
                    <Badge tone={stateBadgeTone(item.state)}>{stateLabel(item.state)}</Badge>
                  </div>
                </div>
              ))}
            </div>
          )}

          {preview.files_omitted > 0 && (
            <p className="sc-muted">{m("previewOmitted", { count: preview.files_omitted })}</p>
          )}

          {preview.skipped.length > 0 && (
            <div>
              <p className="field-label">{m("skippedTitle")}</p>
              <div className="sc-meta-row">
                {preview.skipped.map((entry, idx) => (
                  <Badge key={`${idx}:${entry}`} tone="off">
                    {entry}
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </Dialog>
  );
}

export function Files({ cwd, home }: { cwd?: string; home?: string }) {
  useLang();
  const listResource = useResource(
    () => http.get<RawFilesList>("/api/rawfiles", { cwd }),
    `rawfiles:${cwd ?? ""}`,
  );
  const [selectedId, setSelectedId] = useState<string>("config");

  const visibleFiles = listResource.data
    ? listResource.data.files.filter(
        (file) => cwd || (file.scope !== "project" && file.scope !== "local"),
      )
    : [];

  const activeId =
    visibleFiles.some((file) => file.id === selectedId)
      ? selectedId
      : (visibleFiles[0]?.id ?? "");

  const docResource = useResource(
    () =>
      activeId
        ? http.get<RawFileDocument>(`/api/rawfiles/${encodeURIComponent(activeId)}`, { cwd })
        : Promise.resolve(null as RawFileDocument | null),
    activeId ? `rawfile:${activeId}:${cwd ?? ""}` : "rawfile:none",
  );

  const [draft, setDraft] = useState("");
  const [saveError, setSaveError] = useState<string | null>(null);
  const [conflict, setConflict] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const bundleScopes: BundleScope[] = cwd ? ["all", "user", "project"] : ["user"];
  const [exportScope, setExportScope] = useState<BundleScope>(bundleScopes[0]);
  const [exportSkipped, setExportSkipped] = useState<string[]>([]);
  const [importOpen, setImportOpen] = useState(false);

  const activeExportScope: BundleScope = bundleScopes.includes(exportScope)
    ? exportScope
    : bundleScopes[0];

  useEffect(() => {
    if (docResource.data) {
      setDraft(docResource.data.text);
      setSaveError(null);
      setConflict(null);
    }
  }, [docResource.data]);

  const doc = docResource.data;
  const dirty = Boolean(doc && !doc.readonly && draft !== doc.text);

  const selectFile = (id: string) => {
    if (id === activeId) return;
    if (dirty && doc && !confirmAction(m("discardConfirm", { label: doc.label }))) return;
    setSelectedId(id);
    setSaveError(null);
    setConflict(null);
  };

  const reloadCurrent = async (force = false) => {
    if (!force && dirty && doc && !confirmAction(m("discardConfirm", { label: doc.label }))) return;
    setSaveError(null);
    setConflict(null);
    await Promise.all([docResource.reload(), listResource.reload()]);
  };

  const revert = () => {
    if (!doc) return;
    setDraft(doc.text);
    setSaveError(null);
    setConflict(null);
  };

  const save = async () => {
    if (!doc || doc.readonly || !dirty || saving) return;
    setSaving(true);
    setSaveError(null);
    setConflict(null);
    try {
      // Backend expects `null` when creating a file that did not exist when loaded.
      const expected = doc.exists ? doc.text : null;
      const saved = await http.put<RawFileDocument>(
        `/api/rawfiles/${encodeURIComponent(doc.id)}`,
        { cwd, text: draft, expected },
      );
      docResource.set(saved);
      setDraft(saved.text);
      if (listResource.data) {
        listResource.set({
          ...listResource.data,
          files: listResource.data.files.map((item) =>
            item.id === saved.id ? { ...item, exists: saved.exists } : item,
          ),
        });
      }
      toast(m("saved", { label: saved.label }));
    } catch (failure) {
      if (failure instanceof ApiError && failure.status === 409) {
        setConflict(failure.message);
      } else {
        setSaveError(errorText(failure));
      }
    } finally {
      setSaving(false);
    }
  };

  const exportBundle = async () => {
    setExportSkipped([]);
    try {
      const result = await http.post<ExportBundleResponse>("/api/rawfiles/export", {
        cwd,
        scope: activeExportScope,
      });
      const date = new Date().toISOString().slice(0, 10);
      downloadJson(result.bundle, `koder-settings-${activeExportScope}-${date}.json`);
      setExportSkipped(result.skipped);
      toast(
        result.skipped.length > 0
          ? m("exportedWithSkipped", { count: result.file_count, skipped: result.skipped.length })
          : m("exportedToast", { count: result.file_count }),
      );
    } catch (failure) {
      toast(errorText(failure), "error");
    }
  };

  return (
    <div className="sc-page">
      <Page title={m("title")} lead={m("lead")} wide>
        <Section title={m("filesTitle")} note={m("filesNote")}>
          {!listResource.data ? (
            listResource.error ? (
              <Empty action={<Button onClick={listResource.reload}>{m("retry")}</Button>}>
                <span className="inline-error">{listResource.error}</span>
              </Empty>
            ) : (
              <p className="quiet">{m("loadingFiles")}</p>
            )
          ) : (
            <div className="sc-files-grid sc-gap-top">
              <nav className="sc-file-picker" aria-label={m("pickerLabel")}>
                {visibleFiles.map((file) => (
                  <button
                    key={file.id}
                    type="button"
                    className="sc-file-btn"
                    aria-current={file.id === activeId ? "true" : undefined}
                    onClick={() => selectFile(file.id)}
                  >
                    <span className="sc-file-btn-name" title={file.path}>
                      {file.label}
                    </span>
                    <span className="sc-file-btn-meta">
                      <Badge>{file.format}</Badge>
                      <Badge tone={file.scope === "managed" ? "warn" : "off"}>
                        {scopeLabel(file.scope)}
                      </Badge>
                      {file.readonly && <Badge tone="off">{m("readonly")}</Badge>}
                      {!file.exists && <Badge tone="off">{m("missing")}</Badge>}
                    </span>
                  </button>
                ))}
              </nav>

              <div className="sc-editor">
                {docResource.error && !doc ? (
                  <Empty action={<Button onClick={() => reloadCurrent(true)}>{m("retry")}</Button>}>
                    <span className="inline-error">{docResource.error}</span>
                  </Empty>
                ) : !doc ? (
                  <p className="quiet">{m("loadingFile")}</p>
                ) : (
                  <>
                    <div className="sc-editor-head">
                      <div className="sc-editor-title">
                        <TailPath path={tilde(doc.path, home)} />
                        <div className="sc-meta-row">
                          <Badge>{doc.format}</Badge>
                          <Badge tone={doc.scope === "managed" ? "warn" : "off"}>
                            {scopeLabel(doc.scope)}
                          </Badge>
                          {doc.readonly && <Badge tone="off">{m("readonly")}</Badge>}
                          {!doc.exists && <Badge tone="off">{m("missing")}</Badge>}
                          {dirty && <Badge tone="live">{m("unsaved")}</Badge>}
                        </div>
                      </div>
                      <div className="sc-editor-actions">
                        {!doc.readonly && (
                          <Button kind="quiet" disabled={!dirty || saving} onClick={revert}>
                            {m("revert")}
                          </Button>
                        )}
                        <Button kind="plain" disabled={saving} onClick={() => reloadCurrent(false)}>
                          {m("reload")}
                        </Button>
                        {!doc.readonly && (
                          <Button
                            kind="decide"
                            disabled={!dirty || saving}
                            busy={saving}
                            onClick={save}
                          >
                            {m("save")}
                          </Button>
                        )}
                      </div>
                    </div>

                    {conflict && (
                      <div className="sc-banner" data-tone="warn">
                        <div className="sc-banner-head">{m("conflictTitle")}</div>
                        <div className="sc-banner-body">{conflict}</div>
                        <div className="sc-banner-body">{m("conflictHint")}</div>
                        <div className="sc-banner-actions">
                          <Button onClick={() => reloadCurrent(true)}>{m("reloadDisk")}</Button>
                        </div>
                      </div>
                    )}

                    {docResource.error && <p className="inline-error">{docResource.error}</p>}

                    {saveError && <p className="inline-error">{saveError}</p>}

                    {!doc.exists && (
                      <p className="sc-muted">
                        {doc.readonly ? m("managedMissing") : m("newFileNote")}
                      </p>
                    )}

                    <textarea
                      className="sc-editor-textarea"
                      value={draft}
                      readOnly={doc.readonly}
                      aria-label={m("editorLabel")}
                      placeholder={
                        doc.readonly
                          ? ""
                          : doc.format === "json"
                            ? "{\n  \n}"
                            : "# Koder configuration\n"
                      }
                      spellCheck={false}
                      autoCapitalize="off"
                      autoComplete="off"
                      autoCorrect="off"
                      onChange={(event) => {
                        setDraft(event.target.value);
                        if (saveError) setSaveError(null);
                      }}
                      onKeyDown={(event) => {
                        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
                          event.preventDefault();
                          void save();
                        }
                      }}
                    />

                    <div className="sc-editor-foot">
                      <span className="num">
                        {m("editorStats", { lines: lineCount(draft), bytes: formatBytes(draft) })}
                      </span>
                      {!doc.readonly && <span>{m("saveShortcut")}</span>}
                    </div>
                  </>
                )}
              </div>
            </div>
          )}
        </Section>

        <Section title={m("bundleTitle")} note={m("bundleNote")}>
          <Row
            label={m("exportLabel")}
            hint={inlineCode(m("exportHint"))}
            note={
              exportSkipped.length > 0
                ? `${m("skippedTitle")}: ${exportSkipped.join(", ")}`
                : undefined
            }
          >
            <div className="sc-inline-end">
              {bundleScopes.length > 1 && (
                <Segmented<BundleScope>
                  value={activeExportScope}
                  label={m("exportScope")}
                  options={bundleScopes.map((item) => ({
                    value: item,
                    label: bundleScopeLabel(item),
                  }))}
                  onChange={setExportScope}
                />
              )}
              <Button onClick={exportBundle}>{m("exportAction")}</Button>
            </div>
          </Row>

          <Row label={m("importLabel")} hint={m("importHint")}>
            <Button onClick={() => setImportOpen(true)}>{m("importAction")}</Button>
          </Row>
        </Section>

        {importOpen && (
          <ImportBundleDialog
            cwd={cwd}
            home={home}
            scopes={bundleScopes}
            onClose={() => setImportOpen(false)}
            onImported={async (result) => {
              setImportOpen(false);
              toast(
                result.backups.length > 0
                  ? m("importedToastBackups", {
                      written: result.written,
                      backups: result.backups.length,
                    })
                  : m("importedToast", { written: result.written }),
              );
              await Promise.all([listResource.reload(), docResource.reload()]);
            }}
          />
        )}
      </Page>
    </div>
  );
}
