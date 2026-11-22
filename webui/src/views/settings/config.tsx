// `config.yaml` as rows. The schema decides the control, so every key the
// command line accepts can be edited here, including ones added later.

import { createContext, type ReactNode, useContext } from "react";
import { errorText, http } from "../../core/http";
import { currentLang, defineMessages, useLang } from "../../i18n";
import {
  KeyValueInput,
  ListInput,
  NumberInput,
  Row,
  SecretInput,
  Segmented,
  Select,
  TextInput,
  Toggle,
  toast,
  useResource,
} from "../../ui/form";
import { CONFIG_META, type KeyMeta } from "./configMeta";

const m = defineMessages(
  {
    saved: "Saved",
    envOverride: "Overridden by ${name} in the gateway's environment; this value is not used.",
    effectNew: "Applies to new sessions.",
    effectTerminal: "Used by the terminal only.",
    replace: "Replace",
    set: "Set",
    clear: "Clear",
    reset: "Reset",
    notSet: "Not set",
    invalid: "config.yaml is not valid, so these controls are read-only. Repair it under Files.",
    loadFailed: "Could not read the configuration: {error}",
    default: "default",
  },
  {
    saved: "已保存",
    envOverride: "被网关环境变量 ${name} 覆盖，此处的值不会生效。",
    effectNew: "对新会话生效。",
    effectTerminal: "仅终端使用。",
    replace: "更换",
    set: "设置",
    clear: "清除",
    reset: "恢复默认",
    notSet: "未设置",
    invalid: "config.yaml 无效，以下控件为只读。请在“文件”中修复。",
    loadFailed: "无法读取配置：{error}",
    default: "默认",
  },
);

export interface ConfigData {
  path: string;
  exists: boolean;
  schema: any;
  values: Record<string, any>;
  defaults: Record<string, any>;
  env: Record<string, { name: string; active: boolean }>;
  error: string | null;
}

interface ConfigApi {
  data: ConfigData;
  save: (dotted: string, value: unknown) => Promise<void>;
  reset: (dotted: string) => Promise<void>;
}

const ConfigContext = createContext<ConfigApi | null>(null);

export function useConfig(): ConfigApi {
  const value = useContext(ConfigContext);
  if (!value) throw new Error("ConfigProvider is missing");
  return value;
}

/** Loads the configuration once for the pages below it. */
export function ConfigProvider({ children }: { children: ReactNode }) {
  useLang();
  const resource = useResource(() => http.get<ConfigData>("/api/config"), "config");
  if (resource.error && !resource.data) {
    return <p className="inline-error">{m("loadFailed", { error: resource.error })}</p>;
  }
  if (!resource.data) return <p className="quiet">…</p>;
  const change = async (body: unknown) => {
    try {
      resource.set(await http.patch<ConfigData>("/api/config", body));
      toast(m("saved"));
    } catch (error) {
      toast(errorText(error), "error");
      await resource.reload();
    }
  };
  const api: ConfigApi = {
    data: resource.data,
    save: (dotted, value) => change({ set: { [dotted]: value } }),
    reset: (dotted) => change({ unset: [dotted] }),
  };
  return (
    <ConfigContext.Provider value={api}>
      {resource.data.error && <p className="inline-error">{m("invalid")}</p>}
      {children}
    </ConfigContext.Provider>
  );
}

/* Schema ------------------------------------------------------------------- */

interface Node {
  type: "string" | "integer" | "number" | "boolean" | "enum" | "array" | "map" | "object" | "unknown";
  nullable: boolean;
  options?: string[];
  description?: string;
  properties?: Record<string, any>;
}

function resolve(schema: any, node: any): any {
  if (node && node.$ref) {
    const name = String(node.$ref).split("/").pop()!;
    return { ...schema.$defs?.[name], description: node.description ?? schema.$defs?.[name]?.description };
  }
  return node;
}

function describe(schema: any, raw: any): Node {
  let node = resolve(schema, raw) ?? {};
  let nullable = false;
  const description = raw?.description ?? node.description;
  if (Array.isArray(node.anyOf)) {
    const parts = node.anyOf.filter((part: any) => part.type !== "null");
    nullable = parts.length !== node.anyOf.length;
    node = resolve(schema, parts[0]) ?? {};
  }
  if (Array.isArray(node.enum)) return { type: "enum", nullable, options: node.enum.map(String), description };
  if (node.type === "object" && node.properties) {
    return { type: "object", nullable, properties: node.properties, description };
  }
  if (node.type === "object") return { type: "map", nullable, description };
  if (node.type === "array") return { type: "array", nullable, description };
  if (["string", "integer", "number", "boolean"].includes(node.type)) {
    return { type: node.type, nullable, description };
  }
  return { type: "unknown", nullable, description };
}

function nodeAt(schema: any, dotted: string): Node | null {
  let node: any = schema;
  for (const key of dotted.split(".")) {
    const here = describe(schema, node);
    const next = (node.properties ?? here.properties)?.[key];
    if (!next) return null;
    node = next;
  }
  return describe(schema, node);
}

function valueAt(values: Record<string, any>, dotted: string): any {
  let current: any = values;
  for (const key of dotted.split(".")) {
    if (current === null || typeof current !== "object") return undefined;
    current = current[key];
  }
  return current;
}

/** Every leaf key under `section`, in schema order. */
export function leafKeys(schema: any, section: string): string[] {
  const node = nodeAt(schema, section);
  if (!node || node.type !== "object") return node ? [section] : [];
  return Object.keys(node.properties ?? {}).flatMap((key) => leafKeys(schema, `${section}.${key}`));
}

function metaFor(dotted: string): KeyMeta | undefined {
  return CONFIG_META[dotted];
}

function humanize(dotted: string): string {
  const leaf = dotted.split(".").pop() ?? dotted;
  return leaf.charAt(0).toUpperCase() + leaf.slice(1).replace(/_/g, " ");
}

/* Rows --------------------------------------------------------------------- */

export function ConfigRow({ path, label, hint }: { path: string; label?: string; hint?: string }) {
  useLang();
  const { data, save, reset } = useConfig();
  const node = nodeAt(data.schema, path);
  if (!node) return null;
  const meta = metaFor(path);
  const lang = currentLang();
  const text = meta?.[lang] ?? meta?.en;
  const value = valueAt(data.values, path);
  const fallback = valueAt(data.defaults, path);
  const env = data.env[path];
  const disabled = Boolean(data.error);
  const note = env?.active
    ? m("envOverride", { name: env.name })
    : meta?.effect === "new"
      ? m("effectNew")
      : meta?.effect === "terminal"
        ? m("effectTerminal")
        : undefined;
  const optionLabel = (option: string) => meta?.options?.[option]?.[lang] ?? option;

  let control: ReactNode;
  let stack = false;
  if (value && typeof value === "object" && value.$secret) {
    control = (
      <SecretInput
        present={Boolean(value.set)}
        disabled={disabled}
        label={text?.[0]}
        replaceLabel={m("replace")}
        setLabel={m("set")}
        clearLabel={m("clear")}
        onCommit={(next) => void save(path, next)}
      />
    );
  } else if (node.type === "boolean") {
    control = (
      <Toggle checked={Boolean(value)} disabled={disabled} label={text?.[0]} onChange={(next) => void save(path, next)} />
    );
  } else if (node.type === "enum") {
    const options = (node.options ?? []).map((option) => ({ value: option, label: optionLabel(option) }));
    const compact = options.length <= 3 && options.every((option) => option.label.length <= 12);
    control = compact ? (
      <Segmented value={String(value ?? fallback ?? "")} options={options} disabled={disabled} label={text?.[0]} onChange={(next) => void save(path, next)} />
    ) : (
      <Select value={String(value ?? fallback ?? "")} options={options} disabled={disabled} label={text?.[0]} onChange={(next) => void save(path, next)} />
    );
  } else if (meta?.options) {
    // A free-text key whose known values are listed.
    const known = Object.keys(meta.options);
    const options = (known.includes(String(value)) ? known : [...known, String(value)]).map((option) => ({
      value: option,
      label: optionLabel(option),
    }));
    control = <Select value={String(value ?? "")} options={options} disabled={disabled} label={text?.[0]} onChange={(next) => void save(path, next)} />;
  } else if (node.type === "integer" || node.type === "number") {
    control = (
      <NumberInput
        value={typeof value === "number" ? value : null}
        placeholder={meta?.placeholder ?? (fallback === null || fallback === undefined ? m("default") : String(fallback))}
        disabled={disabled}
        label={text?.[0]}
        onCommit={(next) => void (next === null ? reset(path) : save(path, next))}
      />
    );
  } else if (node.type === "array") {
    stack = true;
    control = (
      <ListInput value={Array.isArray(value) ? value.map(String) : []} disabled={disabled} label={text?.[0]} onChange={(next) => void save(path, next)} />
    );
  } else if (node.type === "map") {
    stack = true;
    control = (
      <KeyValueInput value={value && typeof value === "object" ? value : {}} disabled={disabled} onChange={(next) => void save(path, next)} />
    );
  } else {
    control = (
      <TextInput
        value={value === null || value === undefined ? "" : String(value)}
        placeholder={meta?.placeholder ?? (node.nullable ? m("notSet") : undefined)}
        mono={meta?.mono}
        disabled={disabled}
        label={text?.[0]}
        suggest={meta?.suggest}
        onCommit={(next) => void save(path, next.trim() === "" && node.nullable ? null : next.trim())}
      />
    );
  }

  return (
    <Row
      label={label ?? text?.[0] ?? humanize(path)}
      hint={hint ?? text?.[1] ?? (text ? undefined : node.description)}
      code={path}
      note={note}
      stack={stack}
    >
      {control}
    </Row>
  );
}

export function ConfigRows({ paths }: { paths: string[] }) {
  return (
    <>
      {paths.map((path) => (
        <ConfigRow key={path} path={path} />
      ))}
    </>
  );
}

/** Keys of `sections` that no page has placed yet, so nothing is unreachable. */
export function unplacedKeys(schema: any, placed: Set<string>): string[] {
  return Object.keys(schema.properties ?? {})
    .flatMap((section) => leafKeys(schema, section))
    .filter((key) => !placed.has(key) && !CONFIG_META[key]?.hidden);
}
