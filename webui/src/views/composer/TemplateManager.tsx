// Modal manager for user-defined reusable prompt templates, stored in shared
// web preferences (`~/.koder/web.json`) so every browser shares them.

import { Pencil, Plus, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { setPrefs, usePrefs, type PromptTemplate } from "../../core/prefs";
import { defineMessages, useLang } from "../../i18n";

const m = defineMessages(
  {
    title: "Prompt templates",
    subtitle: "Reusable snippets shown in the composer + menu.",
    empty: "No custom templates yet. Add one for prompts you send often.",
    nameLabel: "Name",
    namePlaceholder: "e.g. Security audit",
    bodyLabel: "Prompt",
    bodyPlaceholder: "Write the prompt text to insert…",
    add: "New template",
    save: "Save template",
    update: "Update template",
    cancel: "Cancel",
    insert: "Insert",
    edit: "Edit",
    remove: "Delete",
    close: "Done",
  },
  {
    title: "提示模板",
    subtitle: "可复用的常用提示，会显示在输入框的 + 菜单中。",
    empty: "还没有自定义模板。把经常发送的提示保存下来以便一键插入。",
    nameLabel: "名称",
    namePlaceholder: "例如：安全审计",
    bodyLabel: "提示内容",
    bodyPlaceholder: "输入要插入的提示正文…",
    add: "新建模板",
    save: "保存模板",
    update: "更新模板",
    cancel: "取消",
    insert: "插入",
    edit: "编辑",
    remove: "删除",
    close: "完成",
  },
);

interface Props {
  onClose: () => void;
  onInsert?: (body: string) => void;
}

export function TemplateManager({ onClose, onInsert }: Props) {
  useLang();
  const prefs = usePrefs();
  const dialog = useRef<HTMLDialogElement>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");

  useEffect(() => {
    const el = dialog.current;
    if (el && !el.open) el.showModal();
  }, []);

  const templates = prefs.promptTemplates;
  const showForm = creating || editingId !== null;

  const startCreate = () => {
    setEditingId(null);
    setTitle("");
    setBody("");
    setCreating(true);
  };

  const startEdit = (tpl: PromptTemplate) => {
    setCreating(false);
    setEditingId(tpl.id);
    setTitle(tpl.title);
    setBody(tpl.body);
  };

  const cancelForm = () => {
    setCreating(false);
    setEditingId(null);
    setTitle("");
    setBody("");
  };

  const save = () => {
    const cleanTitle = title.trim();
    const cleanBody = body.trim();
    if (!cleanTitle || !cleanBody) return;
    if (editingId) {
      setPrefs({
        promptTemplates: templates.map((item) =>
          item.id === editingId ? { ...item, title: cleanTitle, body: cleanBody } : item,
        ),
      });
    } else {
      const id = `tpl-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
      setPrefs({
        promptTemplates: [...templates, { id, title: cleanTitle, body: cleanBody }],
      });
    }
    cancelForm();
  };

  const remove = (id: string) => {
    setPrefs({ promptTemplates: templates.filter((item) => item.id !== id) });
    if (editingId === id) cancelForm();
  };

  return (
    <dialog
      ref={dialog}
      className="dialog tpl-dialog"
      onClose={onClose}
      onClick={(event) => {
        if (event.target === dialog.current) onClose();
      }}
      aria-label={m("title")}
    >
      <header className="tpl-head">
        <div>
          <h2>{m("title")}</h2>
          <p className="quiet">{m("subtitle")}</p>
        </div>
        <button type="button" className="icon-btn" aria-label={m("close")} onClick={onClose}>
          <X size={15} strokeWidth={1.75} />
        </button>
      </header>

      <div className="tpl-body">
        {showForm ? (
          <div className="tpl-form">
            <label>
              <span>{m("nameLabel")}</span>
              <input
                type="text"
                value={title}
                placeholder={m("namePlaceholder")}
                maxLength={120}
                autoFocus
                onChange={(event) => setTitle(event.target.value)}
              />
            </label>
            <label>
              <span>{m("bodyLabel")}</span>
              <textarea
                rows={4}
                value={body}
                placeholder={m("bodyPlaceholder")}
                maxLength={8000}
                onChange={(event) => setBody(event.target.value)}
              />
            </label>
            <div className="tpl-form-actions">
              <button type="button" className="btn" onClick={cancelForm}>
                {m("cancel")}
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={!title.trim() || !body.trim()}
                onClick={save}
              >
                {m(editingId ? "update" : "save")}
              </button>
            </div>
          </div>
        ) : (
          <>
            {templates.length === 0 ? (
              <p className="quiet tpl-empty">{m("empty")}</p>
            ) : (
              <ul className="tpl-list">
                {templates.map((tpl) => (
                  <li key={tpl.id} className="tpl-row">
                    <div className="tpl-info">
                      <strong>{tpl.title}</strong>
                      <p className="quiet">{tpl.body}</p>
                    </div>
                    <div className="tpl-row-actions">
                      {onInsert && (
                        <button
                          type="button"
                          className="btn btn-quiet"
                          onClick={() => {
                            onInsert(tpl.body);
                            onClose();
                          }}
                        >
                          {m("insert")}
                        </button>
                      )}
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={m("edit")}
                        title={m("edit")}
                        onClick={() => startEdit(tpl)}
                      >
                        <Pencil size={13} strokeWidth={1.75} />
                      </button>
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={m("remove")}
                        title={m("remove")}
                        onClick={() => remove(tpl.id)}
                      >
                        <Trash2 size={13} strokeWidth={1.75} />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>

      <footer>
        {!showForm && (
          <button type="button" className="btn" onClick={startCreate}>
            <Plus size={13} strokeWidth={2} />
            {m("add")}
          </button>
        )}
        <span className="spacer" />
        <button type="button" className="btn btn-primary" onClick={onClose}>
          {m("close")}
        </button>
      </footer>
    </dialog>
  );
}
