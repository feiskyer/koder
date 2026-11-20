// How a tool call reads in the transcript: a verb, the one argument that
// matters, and what the result amounts to. Mirrors koder_agent/ui/panels/tools.py.

import { structuredPatch } from "diff";
import type { ToolBlock } from "./types";

const VERBS: Record<string, string> = {
  read_file: "Read",
  write_file: "Wrote",
  edit_file: "Edited",
  append_file: "Edited",
  notebook_edit: "Edited",
  list_directory: "Listed",
  glob_search: "Searched",
  grep_search: "Searched",
  run_shell: "Ran",
  exec_command: "Ran",
  write_stdin: "Polled",
  apply_patch: "Patched",
  view_image: "Viewed",
  run_powershell: "Ran",
  git_command: "Ran",
  web_search: "Searched web",
  web_fetch: "Fetched",
  task_delegate: "Delegated",
  agent_tool: "Delegated",
  todo_write: "Updated plan",
  todo_read: "Read plan",
};

export const READ_ONLY = new Set(["read_file", "list_directory", "glob_search", "grep_search"]);
export const SHELL = new Set(["run_shell", "exec_command", "run_powershell", "git_command", "write_stdin"]);
export const FILE_EDIT = new Set(["write_file", "edit_file", "append_file", "notebook_edit", "apply_patch"]);
export const PLAN = new Set(["todo_write"]);

const text = (inputs: ToolBlock["inputs"], ...keys: string[]): string => {
  for (const key of keys) {
    const value = inputs?.[key];
    if (typeof value === "string" && value) return value;
  }
  return "";
};

export function verb(name: string): string {
  if (VERBS[name]) return VERBS[name];
  const mcp = /^mcp__(.+?)__(.+)$/.exec(name);
  return mcp ? `${mcp[1]} · ${mcp[2]}` : name || "Tool";
}

export function relative(path: string, cwd?: string | null): string {
  if (cwd && path.startsWith(`${cwd}/`)) return path.slice(cwd.length + 1);
  return path;
}

export function target(block: ToolBlock, cwd?: string | null): string {
  const { name, inputs } = block;
  if (!inputs) return "";
  if (name === "grep_search") {
    const where = text(inputs, "path");
    const pattern = JSON.stringify(text(inputs, "pattern"));
    return where && where !== "." ? `${pattern} in ${relative(where, cwd)}` : pattern;
  }
  if (name === "glob_search") return text(inputs, "pattern");
  if (name === "web_search") return text(inputs, "query");
  if (SHELL.has(name)) {
    const command = text(inputs, "command", "cmd", "args");
    return name === "git_command" && command && !command.startsWith("git") ? `git ${command}` : command;
  }
  if (name === "task_delegate" || name === "agent_tool") {
    const tasks = inputs.tasks;
    if (Array.isArray(tasks) && tasks.length > 1) return `${tasks.length} tasks`;
    return text(inputs, "description", "prompt", "subagent_type");
  }
  const path = text(inputs, "path", "file_path", "filename", "directory", "notebook_path");
  return path ? relative(path, cwd) : text(inputs, "url", "query", "agent_id", "task_id");
}

export interface ShellResult {
  body: string;
  exit: number | null;
}

/** Shell output with the runtime's exit marker lifted out of the text. */
export function shellResult(output: string): ShellResult {
  const marked = /\n?\[exit code\]:\s*(-?\d+)\s*$/.exec(output) ?? /\n?Exit code:\s*(-?\d+)\s*$/.exec(output);
  if (!marked) return { body: output, exit: null };
  return { body: output.slice(0, marked.index).replace(/\s+$/, ""), exit: Number(marked[1]) };
}

export interface DiffRow {
  kind: "add" | "del" | "ctx" | "hunk";
  old: number | null;
  new: number | null;
  text: string;
}

export interface FileDiff {
  path: string;
  rows: DiffRow[];
  added: number;
  removed: number;
}

export function parseDiff(patch: string): FileDiff[] {
  const files: FileDiff[] = [];
  let file: FileDiff | null = null;
  let oldLine = 0;
  let newLine = 0;
  for (const line of patch.split("\n")) {
    if (line.startsWith("--- ")) {
      file = { path: "", rows: [], added: 0, removed: 0 };
      files.push(file);
      continue;
    }
    if (line.startsWith("+++ ")) {
      if (file) file.path = line.slice(4).replace(/^[ab]\//, "").split("\t")[0];
      continue;
    }
    if (!file) continue;
    const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
    if (hunk) {
      oldLine = Number(hunk[1]);
      newLine = Number(hunk[2]);
      if (file.rows.length) file.rows.push({ kind: "hunk", old: null, new: null, text: "" });
    } else if (line.startsWith("+")) {
      file.rows.push({ kind: "add", old: null, new: newLine++, text: line.slice(1) });
      file.added += 1;
    } else if (line.startsWith("-")) {
      file.rows.push({ kind: "del", old: oldLine++, new: null, text: line.slice(1) });
      file.removed += 1;
    } else if (line.startsWith(" ")) {
      file.rows.push({ kind: "ctx", old: oldLine++, new: newLine++, text: line.slice(1) });
    }
  }
  return files.filter((entry) => entry.rows.length);
}

/** The unified diff a file tool appended to its result, if any. */
export function resultDiff(output: string): { head: string; files: FileDiff[] } {
  const marker = "---DIFF---\n";
  const at = output.indexOf(marker);
  if (at >= 0) return { head: output.slice(0, at).trim(), files: parseDiff(output.slice(at + marker.length)) };
  if (output.startsWith("--- ") && output.includes("\n+++ ")) return { head: "", files: parseDiff(output) };
  return { head: output, files: [] };
}

export function countLines(value: string): number {
  const trimmed = value.replace(/\n+$/, "");
  return trimmed ? trimmed.split("\n").length : 0;
}

export function summary(block: ToolBlock): string {
  const { name, output } = block;
  if (!output.trim()) return "";
  const first = output.trim().split("\n", 1)[0];
  if (name === "read_file") return `${countLines(output)} lines`;
  if (name === "list_directory") return `${countLines(output)} items`;
  if (name === "glob_search" || name === "grep_search") {
    return /^No (matches|files) found/.test(first) ? "no matches" : `${countLines(output)} results`;
  }
  if (name === "web_fetch") return `${countLines(output)} lines`;
  return "";
}

export interface PlanItem {
  content: string;
  status: string;
}

export function planItems(block: ToolBlock): PlanItem[] {
  let todos: unknown = block.inputs?.todos;
  if (typeof todos === "string") {
    try {
      todos = JSON.parse(todos);
    } catch {
      todos = [];
    }
  }
  if (!Array.isArray(todos)) return [];
  return todos
    .filter((item): item is Record<string, unknown> => typeof item === "object" && item !== null)
    .map((item) => ({ content: String(item.content ?? ""), status: String(item.status ?? "pending") }));
}

/** The change between two versions of a file, as the rows a diff view shows. */
export function diffOf(path: string, before: string, after: string): FileDiff {
  const patch = structuredPatch(path, path, before, after, "", "", { context: 3 });
  const file: FileDiff = { path, rows: [], added: 0, removed: 0 };
  for (const hunk of patch.hunks) {
    if (file.rows.length) file.rows.push({ kind: "hunk", old: null, new: null, text: "" });
    let oldLine = hunk.oldStart;
    let newLine = hunk.newStart;
    for (const line of hunk.lines) {
      const text = line.slice(1);
      if (line.startsWith("+")) {
        file.rows.push({ kind: "add", old: null, new: newLine++, text });
        file.added += 1;
      } else if (line.startsWith("-")) {
        file.rows.push({ kind: "del", old: oldLine++, new: null, text });
        file.removed += 1;
      } else if (line.startsWith(" ")) {
        file.rows.push({ kind: "ctx", old: oldLine++, new: newLine++, text });
      }
    }
  }
  return file;
}
