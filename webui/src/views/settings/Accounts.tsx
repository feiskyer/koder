// Provider OAuth sign-in and the credential Vault.
// Tokens and Vault values are never returned by the server or shown here.

import { Check, Copy, ExternalLink, Lock, Plus, RefreshCw, Unlock } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { parseTime, shortPath } from "../../core/format";
import { ApiError, errorText, http, withQuery } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import "../../styles/settings-system.css";
import {
  attempt,
  Badge,
  Button,
  confirmAction,
  Dialog,
  Empty,
  Field,
  Page,
  Section,
  TextInput,
  toast,
  useResource,
} from "../../ui/form";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    title: "Accounts & Vault",
    lead: "Sign in to model providers and manage credentials stored in the Koder Vault. Tokens and secret values are never displayed.",
    refresh: "Refresh",
    loading: "Loading accounts…",
    retry: "Try again",
    providers: "Providers",
    providersNote: "Active model: `{provider}/{model}`.",
    flowBrowser: "browser",
    flowDevice: "device code",
    flowKey: "API key",
    inUse: "in use",
    vaultBacked: "vault",
    terminalOnly: "terminal only",
    statusValid: "signed in",
    statusConfigured: "configured",
    statusProviderManaged: "provider managed",
    statusExpired: "expired",
    statusVaultManaged: "stored in vault",
    statusNotConfigured: "not signed in",
    statusUnavailable: "unavailable",
    signIn: "Sign in",
    signInAgain: "Reconnect",
    signOut: "Sign out",
    signOutConfirm: "Sign out of {name}? Stored tokens for this provider will be removed.",
    signedOut: "Signed out of {name}.",
    signedIn: "Signed in to {name}.",
    loginCancelled: "Sign-in cancelled.",
    accountLabel: "Account: {account}",
    expiresAt: "Expires {time}",
    renewable: "auto-refreshes",
    modelsCount: "{count} models",
    keyEnvHint: "Configured via `${env}` or config.yaml under Models.",
    copilotReplaceHint: "Stored in LiteLLM cache. Sign in again to replace it.",
    terminalVaultHint: "This provider's credential is stored in the Vault. Run this command in a terminal:",
    terminalCodeHint: "Sign in with a pasted authorization code here, or run in a terminal:",
    signInWithCode: "Sign in with code",
    codeTitle: "Paste authorization code",
    codeHint: "Open the sign-in page, approve access, then paste the code (or redirect URL) below:",
    codePlaceholder: "Paste authorization code or code#state…",
    codeSubmit: "Complete sign-in",
    vaultUnlockTitle: "Unlock passphrase Vault for this session",
    vaultUnlockHint: "Passphrase stays in memory only (auto-locks after 15 min idle) and is never saved to disk.",
    vaultPassphrasePlaceholder: "Enter Vault passphrase…",
    vaultUnlock: "Unlock",
    vaultLock: "Lock",
    vaultUnlockedToast: "Vault unlocked for this session.",
    vaultLockedToast: "Vault locked.",
    browserTitle: "Finish sign-in in your browser",
    browserHint: "Open the sign-in page below. After you approve, your browser redirects to `{callback}` on the machine running Koder.",
    openSignIn: "Open sign-in page",
    copyLink: "Copy link",
    deviceTitle: "Approve this device",
    deviceHint: "Open the verification page and enter this code:",
    openVerification: "Open verification page",
    copyCode: "Copy code",
    waiting: "Waiting for confirmation ({seconds}s left)…",
    cancel: "Cancel",
    loginFailed: "Sign-in did not finish",
    dismiss: "Dismiss",
    copied: "Copied",
    copyFailed: "Could not copy to clipboard.",
    copyCommand: "Copy command",
    copyUri: "Copy URI",
    vault: "Credential Vault",
    vaultNote: "Encrypted local store for secrets referenced as `vault://name`.",
    vaultLoading: "Checking the Vault…",
    vaultMissing: "not set up",
    vaultLocked: "locked",
    vaultUnlocked: "unlocked",
    backendKeychain: "keychain",
    backendPassphrase: "passphrase",
    vaultMissingText: "The Vault has not been initialized yet. Run this command on the machine running Koder to create it:",
    vaultPassphraseText: "This Vault is unlocked with a passphrase, so it must be managed from a terminal:",
    vaultLockedText: "The Vault could not be unlocked from the web client. Manage it from a terminal:",
    vaultEmpty: "No credentials stored in the Vault yet. Add an entry to reference it as `vault://name`.",
    addEntry: "Add credential",
    replaceEntry: "Replace",
    deleteEntry: "Delete",
    deleteEntryConfirm: "Delete credential “{name}” from the Vault? This cannot be undone.",
    entryAdded: "Credential saved.",
    entryReplaced: "Credential replaced.",
    entryDeleted: "Credential deleted.",
    rev: "rev {n}",
    dialogAddTitle: "Add Vault credential",
    dialogReplaceTitle: "Replace Vault credential",
    fieldName: "Name",
    fieldNameHint: "Letters, digits, `.`, `_` and `-` in segments separated by `/`, for example `github/work`.",
    fieldValue: "Secret value",
    fieldValueHint: "Hidden while typing and never shown again after saving.",
    fieldValuePlaceholder: "Paste secret value",
    save: "Save",
  },
  {
    title: "账号与保险库",
    lead: "登录模型供应商账号，并管理保存在 Koder 保险库中的凭据。令牌和密钥内容永远不会在这里显示。",
    refresh: "刷新",
    loading: "正在加载账号…",
    retry: "重试",
    providers: "供应商",
    providersNote: "当前模型：`{provider}/{model}`。",
    flowBrowser: "浏览器",
    flowDevice: "设备码",
    flowKey: "API 密钥",
    inUse: "使用中",
    vaultBacked: "保险库",
    terminalOnly: "仅限终端",
    statusValid: "已登录",
    statusConfigured: "已配置",
    statusProviderManaged: "由供应商托管",
    statusExpired: "已过期",
    statusVaultManaged: "存于保险库",
    statusNotConfigured: "未登录",
    statusUnavailable: "不可用",
    signIn: "登录",
    signInAgain: "重新登录",
    signOut: "退出登录",
    signOutConfirm: "确定退出 {name}？该供应商已保存的令牌将被移除。",
    signedOut: "已退出 {name}。",
    signedIn: "已登录 {name}。",
    loginCancelled: "已取消登录。",
    accountLabel: "账号：{account}",
    expiresAt: "到期时间 {time}",
    renewable: "自动续期",
    modelsCount: "{count} 个模型",
    keyEnvHint: "通过 `${env}` 或“模型”页面中的 config.yaml 配置。",
    copilotReplaceHint: "保存在 LiteLLM 缓存中。如需更换，请重新登录。",
    terminalVaultHint: "该供应商的凭据保存在保险库中，请在终端运行以下命令：",
    terminalCodeHint: "可直接在网页粘贴授权码登录，或在终端运行：",
    signInWithCode: "授权码登录",
    codeTitle: "粘贴授权码完成登录",
    codeHint: "打开登录页面完成授权后，将页面显示的授权码（或完整回调 URL）粘贴到下方：",
    codePlaceholder: "粘贴授权码或 code#state…",
    codeSubmit: "完成登录",
    vaultUnlockTitle: "在当前会话解锁口令保险库",
    vaultUnlockHint: "口令仅驻留内存（闲置 15 分钟自动锁定），绝不落盘或回传。",
    vaultPassphrasePlaceholder: "输入保险库口令…",
    vaultUnlock: "解锁",
    vaultLock: "锁定",
    vaultUnlockedToast: "保险库已在当前会话解锁。",
    vaultLockedToast: "保险库已锁定。",
    browserTitle: "在浏览器中完成登录",
    browserHint: "打开下方登录页面并授权。完成后浏览器会跳转至运行 Koder 的本机地址 `{callback}`。",
    openSignIn: "打开登录页面",
    copyLink: "复制链接",
    deviceTitle: "验证此设备",
    deviceHint: "打开验证页面并输入下方设备码：",
    openVerification: "打开验证页面",
    copyCode: "复制设备码",
    waiting: "等待确认（剩余 {seconds} 秒）…",
    cancel: "取消",
    loginFailed: "登录未完成",
    dismiss: "关闭",
    copied: "已复制",
    copyFailed: "无法复制到剪贴板。",
    copyCommand: "复制命令",
    copyUri: "复制 URI",
    vault: "凭据保险库",
    vaultNote: "本地加密存储，可通过 `vault://name` 引用其中的密钥。",
    vaultLoading: "正在检查保险库…",
    vaultMissing: "未初始化",
    vaultLocked: "已锁定",
    vaultUnlocked: "已解锁",
    backendKeychain: "系统钥匙串",
    backendPassphrase: "口令加密",
    vaultMissingText: "保险库尚未初始化。请在运行 Koder 的机器上执行以下命令来创建：",
    vaultPassphraseText: "此保险库使用口令解锁，需要在终端中管理：",
    vaultLockedText: "无法从网页端解锁此保险库，请在终端中管理：",
    vaultEmpty: "保险库中还没有保存任何凭据。添加一条后即可通过 `vault://name` 引用。",
    addEntry: "添加凭据",
    replaceEntry: "更换",
    deleteEntry: "删除",
    deleteEntryConfirm: "从保险库中删除凭据“{name}”？此操作无法撤销。",
    entryAdded: "凭据已保存。",
    entryReplaced: "凭据已更换。",
    entryDeleted: "凭据已删除。",
    rev: "版本 {n}",
    dialogAddTitle: "添加保险库凭据",
    dialogReplaceTitle: "更换保险库凭据",
    fieldName: "名称",
    fieldNameHint: "由字母、数字、`.`、`_` 和 `-` 组成，可用 `/` 分段，例如 `github/work`。",
    fieldValue: "密钥值",
    fieldValueHint: "输入时隐藏，保存后不会再次显示。",
    fieldValuePlaceholder: "粘贴密钥值",
    save: "保存",
  },
);

interface LoginState {
  login_id: string;
  provider: string;
  flow: "browser" | "device" | "code";
  state: "pending" | "done" | "expired" | "failed";
  error: string | null;
  expires_in: number;
  authorize_url?: string | null;
  callback_local?: boolean;
  callback_url?: string | null;
  manual_code?: boolean;
  user_code?: string | null;
  verification_url?: string | null;
}

interface ProviderEntry {
  id: string;
  name: string;
  description: string | null;
  flow: "browser" | "device" | "key";
  terminal_only: boolean;
  command: string | null;
  callback_local: boolean;
  callback_url: string | null;
  stored: boolean;
  status: string;
  account: string | null;
  expires_at: string | null;
  renewable: boolean;
  vault: boolean;
  models: string[];
  in_use: boolean;
  can_sign_out: boolean;
  key_env: string | null;
  error: string | null;
  login: LoginState | null;
}

interface AccountsData {
  providers: ProviderEntry[];
  model: {
    provider: string | null;
    name: string | null;
    error: string | null;
  };
}

interface VaultEntry {
  name: string;
  uri: string;
  revision: number;
}

interface VaultData {
  path: string;
  configured: boolean;
  backend: "keychain" | "passphrase" | null;
  state: "missing" | "locked" | "unlocked";
  entries: VaultEntry[] | null;
  terminal_only: boolean;
  web_unlocked?: boolean;
  command: string;
  error: string | null;
}

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    toast(m("copied"));
    return true;
  } catch {
    toast(m("copyFailed"), "error");
    return false;
  }
}

function formatExpiry(iso: string | null, lang: string): string | null {
  const date = parseTime(iso);
  if (!date) return null;
  return date.toLocaleString(lang === "zh" ? "zh-CN" : "en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function statusBadge(entry: ProviderEntry): { label: string; tone: "plain" | "live" | "warn" | "off" } {
  switch (entry.status) {
    case "valid":
    case "active":
      return { label: m("statusValid"), tone: "plain" };
    case "configured":
      return { label: m("statusConfigured"), tone: "plain" };
    case "provider_managed":
      return { label: m("statusProviderManaged"), tone: "plain" };
    case "vault_managed":
      return { label: m("statusVaultManaged"), tone: "plain" };
    case "expired":
      return { label: m("statusExpired"), tone: "live" };
    case "unavailable":
      return { label: m("statusUnavailable"), tone: "warn" };
    case "not_configured":
      return { label: m("statusNotConfigured"), tone: "off" };
    default:
      return { label: entry.status, tone: entry.stored ? "plain" : "off" };
  }
}

function flowLabel(flow: ProviderEntry["flow"]): string {
  if (flow === "browser") return m("flowBrowser");
  if (flow === "device") return m("flowDevice");
  return m("flowKey");
}

function CommandStrip({ command }: { command: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="sys-cmd-row">
      <code>{command}</code>
      <button
        type="button"
        className="icon-btn"
        aria-label={m("copyCommand")}
        title={m("copyCommand")}
        onClick={async () => {
          if (await copyText(command)) {
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1500);
          }
        }}
      >
        {copied ? <Check size={14} aria-hidden /> : <Copy size={14} aria-hidden />}
      </button>
    </div>
  );
}

function ActiveLoginPanel({
  login,
  onCompleteCode,
  onCancel,
  onDismiss,
}: {
  login: LoginState;
  onCompleteCode?: (code: string) => Promise<void>;
  onCancel: () => Promise<void>;
  onDismiss: () => void;
}) {
  const [pastedCode, setPastedCode] = useState("");
  const [submittingCode, setSubmittingCode] = useState(false);

  if (login.state !== "pending") {
    return (
      <div className="sys-panel" data-tone="warn">
        <div className="sys-panel-head">
          <span className="sys-panel-title">{m("loginFailed")}</span>
          <Button kind="quiet" onClick={onDismiss}>
            {m("dismiss")}
          </Button>
        </div>
        {login.error && <p className="inline-error">{login.error}</p>}
      </div>
    );
  }

  return (
    <div className="sys-panel" data-tone="live">
      <div className="sys-panel-head">
        <span className="sys-panel-title">
          {login.flow === "device"
            ? m("deviceTitle")
            : login.flow === "code"
              ? m("codeTitle")
              : m("browserTitle")}
        </span>
        <span className="mono num">{m("waiting", { seconds: login.expires_in })}</span>
      </div>

      {login.flow === "code" && (
        <>
          <p>{m("codeHint")}</p>
          <div className="sys-panel-actions">
            {login.authorize_url && (
              <a
                className="btn btn-primary sys-btn-link"
                href={login.authorize_url}
                target="_blank"
                rel="noopener noreferrer"
              >
                <ExternalLink size={14} aria-hidden />
                {m("openSignIn")}
              </a>
            )}
            {login.authorize_url && (
              <Button kind="quiet" onClick={() => void copyText(login.authorize_url!)}>
                <Copy size={14} aria-hidden />
                {m("copyLink")}
              </Button>
            )}
          </div>
          <form
            className="sys-code-form"
            onSubmit={async (event) => {
              event.preventDefault();
              if (!pastedCode.trim() || !onCompleteCode || submittingCode) return;
              setSubmittingCode(true);
              try {
                await onCompleteCode(pastedCode.trim());
                setPastedCode("");
              } finally {
                setSubmittingCode(false);
              }
            }}
          >
            <input
              type="text"
              className="mono"
              value={pastedCode}
              autoComplete="off"
              placeholder={m("codePlaceholder")}
              aria-label={m("codeTitle")}
              onChange={(event) => setPastedCode(event.target.value)}
            />
            <Button
              kind="decide"
              type="submit"
              busy={submittingCode}
              disabled={!pastedCode.trim() || submittingCode}
            >
              {m("codeSubmit")}
            </Button>
            <Button kind="quiet" onClick={onCancel}>
              {m("cancel")}
            </Button>
          </form>
        </>
      )}

      {login.flow === "browser" && (
        <>
          <p>
            {inlineCode(
              m("browserHint", { callback: login.callback_url ?? "localhost" }),
            )}
          </p>
          <div className="sys-panel-actions">
            {login.authorize_url && (
              <a
                className="btn btn-primary sys-btn-link"
                href={login.authorize_url}
                target="_blank"
                rel="noopener noreferrer"
              >
                <ExternalLink size={14} aria-hidden />
                {m("openSignIn")}
              </a>
            )}
            {login.authorize_url && (
              <Button kind="quiet" onClick={() => void copyText(login.authorize_url!)}>
                <Copy size={14} aria-hidden />
                {m("copyLink")}
              </Button>
            )}
            <Button kind="quiet" onClick={onCancel}>
              {m("cancel")}
            </Button>
          </div>
        </>
      )}

      {login.flow === "device" && (
        <>
          <p>{m("deviceHint")}</p>
          {login.user_code && (
            <div className="sys-panel-actions">
              <span className="sys-device-code">{login.user_code}</span>
              <Button kind="plain" onClick={() => void copyText(login.user_code!)}>
                <Copy size={14} aria-hidden />
                {m("copyCode")}
              </Button>
            </div>
          )}
          <div className="sys-panel-actions">
            {login.verification_url && (
              <a
                className="btn btn-primary sys-btn-link"
                href={login.verification_url}
                target="_blank"
                rel="noopener noreferrer"
              >
                <ExternalLink size={14} aria-hidden />
                {m("openVerification")}
              </a>
            )}
            {login.verification_url && (
              <Button kind="quiet" onClick={() => void copyText(login.verification_url!)}>
                <Copy size={14} aria-hidden />
                {m("copyLink")}
              </Button>
            )}
            <Button kind="quiet" onClick={onCancel}>
              {m("cancel")}
            </Button>
          </div>
        </>
      )}
    </div>
  );
}

function VaultEntryDialog({
  target,
  onClose,
  onSaved,
}: {
  target: { mode: "add" } | { mode: "replace"; entry: VaultEntry };
  onClose: () => void;
  onSaved: () => Promise<void>;
}) {
  const replacing = target.mode === "replace";
  const [name, setName] = useState(replacing ? target.entry.name : "");
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const submit = async () => {
    const trimmedName = name.trim();
    if (!trimmedName || !value) return;
    setSaving(true);
    setError(null);
    try {
      const body: Record<string, unknown> = { name: trimmedName, value };
      if (replacing) body.expected_revision = target.entry.revision;
      await http.post("/api/accounts/vault", body);
      setValue("");
      toast(m(replacing ? "entryReplaced" : "entryAdded"));
      await onSaved();
      onClose();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      title={m(replacing ? "dialogReplaceTitle" : "dialogAddTitle")}
      detail={replacing ? target.entry.uri : undefined}
      onClose={onClose}
      size="sm"
      footer={
        <>
          <Button kind="quiet" onClick={onClose} disabled={saving}>
            {m("cancel")}
          </Button>
          <Button
            kind="decide"
            busy={saving}
            disabled={!name.trim() || !value}
            onClick={submit}
          >
            {m("save")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <Field label={m("fieldName")} hint={replacing ? undefined : inlineCode(m("fieldNameHint"))}>
        <TextInput
          value={name}
          onCommit={setName}
          label={m("fieldName")}
          placeholder="github/work"
          mono
          live
          disabled={replacing || saving}
          autoFocus={!replacing}
        />
      </Field>
      <Field label={m("fieldValue")} hint={m("fieldValueHint")}>
        <TextInput
          value={value}
          onCommit={setValue}
          label={m("fieldValue")}
          placeholder={m("fieldValuePlaceholder")}
          type="password"
          mono
          live
          disabled={saving}
          autoFocus={replacing}
        />
      </Field>
    </Dialog>
  );
}

export function Accounts({ home }: { home?: string }) {
  const lang = useLang();
  const accounts = useResource(() => http.get<AccountsData>("/api/accounts"), "accounts");
  const vault = useResource(() => http.get<VaultData>("/api/accounts/vault"), "vault");
  const [logins, setLogins] = useState<Record<string, LoginState>>({});
  const [vaultDialog, setVaultDialog] = useState<
    { mode: "add" } | { mode: "replace"; entry: VaultEntry } | null
  >(null);
  const [passphrase, setPassphrase] = useState("");
  const [unlockingVault, setUnlockingVault] = useState(false);

  // Sync any pending logins reported by the gateway when accounts refresh.
  useEffect(() => {
    const providers = accounts.data?.providers;
    if (!providers) return;
    setLogins((prev) => {
      const next = { ...prev };
      for (const entry of providers) {
        if (entry.login) {
          next[entry.id] = entry.login;
        }
      }
      return next;
    });
  }, [accounts.data]);

  const providersRef = useRef<ProviderEntry[]>([]);
  providersRef.current = accounts.data?.providers ?? [];

  const pendingList = Object.values(logins).filter((item) => item.state === "pending");
  const pendingKey = pendingList.map((item) => item.login_id).sort().join(",");

  const reloadAccounts = accounts.reload;
  const reloadVault = vault.reload;
  const reloadAll = useCallback(async () => {
    await Promise.all([reloadAccounts(), reloadVault()]);
  }, [reloadAccounts, reloadVault]);

  // Poll pending sign-in flows until they finish, expire, fail, or are cancelled.
  useEffect(() => {
    if (!pendingKey) return;
    const ids = pendingKey.split(",");
    let cancelled = false;

    const poll = async () => {
      let finishedAny = false;
      for (const loginId of ids) {
        if (cancelled) return;
        try {
          const latest = await http.get<LoginState>(
            `/api/accounts/login/${encodeURIComponent(loginId)}`,
          );
          if (cancelled) return;
          if (latest.state === "done") {
            finishedAny = true;
            setLogins((prev) => {
              const next = { ...prev };
              delete next[latest.provider];
              return next;
            });
            const providerName =
              providersRef.current.find((item) => item.id === latest.provider)?.name ??
              latest.provider;
            toast(m("signedIn", { name: providerName }));
          } else {
            if (latest.state !== "pending") finishedAny = true;
            setLogins((prev) => ({ ...prev, [latest.provider]: latest }));
          }
        } catch (err) {
          if (cancelled) return;
          if (err instanceof ApiError && err.status === 404) {
            finishedAny = true;
            setLogins((prev) => {
              const next = { ...prev };
              for (const [provider, state] of Object.entries(next)) {
                if (state.login_id === loginId) delete next[provider];
              }
              return next;
            });
          }
        }
      }
      if (finishedAny && !cancelled) {
        await reloadAccounts();
      }
    };

    const timer = window.setInterval(() => {
      void poll();
    }, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [pendingKey, reloadAccounts]);

  const startLogin = async (entry: ProviderEntry) => {
    await attempt(async () => {
      const started = await http.post<LoginState>(
        `/api/accounts/${encodeURIComponent(entry.id)}/login`,
      );
      setLogins((prev) => ({ ...prev, [entry.id]: started }));
    });
  };

  const startCodeLogin = async (entry: ProviderEntry) => {
    await attempt(async () => {
      const started = await http.post<LoginState>(
        `/api/accounts/${encodeURIComponent(entry.id)}/code-login`,
      );
      setLogins((prev) => ({ ...prev, [entry.id]: started }));
    });
  };

  const completeCodeLogin = async (login: LoginState, code: string) => {
    const ok = await attempt(async () => {
      await http.post(`/api/accounts/login/${encodeURIComponent(login.login_id)}/code`, { code });
      setLogins((prev) => {
        const next = { ...prev };
        delete next[login.provider];
        return next;
      });
    }, m("signedIn", { name: providersRef.current.find((p) => p.id === login.provider)?.name ?? login.provider }));
    if (ok) await accounts.reload();
  };

  const unlockVault = async () => {
    if (!passphrase || unlockingVault) return;
    setUnlockingVault(true);
    try {
      const ok = await attempt(async () => {
        await http.post("/api/accounts/vault/unlock", { passphrase });
        setPassphrase("");
      }, m("vaultUnlockedToast"));
      if (ok) await vault.reload();
    } finally {
      setUnlockingVault(false);
    }
  };

  const lockVault = async () => {
    const ok = await attempt(async () => {
      await http.post("/api/accounts/vault/lock", {});
    }, m("vaultLockedToast"));
    if (ok) await vault.reload();
  };

  const cancelLogin = async (login: LoginState) => {
    await attempt(async () => {
      await http.del(`/api/accounts/login/${encodeURIComponent(login.login_id)}`);
      setLogins((prev) => {
        const next = { ...prev };
        delete next[login.provider];
        return next;
      });
    }, m("loginCancelled"));
  };

  const signOut = async (entry: ProviderEntry) => {
    if (!confirmAction(m("signOutConfirm", { name: entry.name }))) return;
    const ok = await attempt(async () => {
      await http.del(`/api/accounts/${encodeURIComponent(entry.id)}`);
      setLogins((prev) => {
        const next = { ...prev };
        delete next[entry.id];
        return next;
      });
    }, m("signedOut", { name: entry.name }));
    if (ok) await accounts.reload();
  };

  const deleteVaultEntry = async (entry: VaultEntry) => {
    if (!confirmAction(m("deleteEntryConfirm", { name: entry.name }))) return;
    const ok = await attempt(async () => {
      await http.del(
        withQuery(`/api/accounts/vault/${encodeURIComponent(entry.name)}`, {
          revision: entry.revision,
        }),
      );
    }, m("entryDeleted"));
    if (ok) await vault.reload();
  };

  const modelNote =
    accounts.data?.model.provider && accounts.data?.model.name
      ? inlineCode(
          m("providersNote", {
            provider: accounts.data.model.provider,
            model: accounts.data.model.name,
          }),
        )
      : undefined;

  const vaultData = vault.data;
  const vaultWritable = Boolean(
    vaultData &&
      vaultData.configured &&
      vaultData.state === "unlocked" &&
      !vaultData.terminal_only &&
      !vaultData.error,
  );

  return (
    <div className="sys-page">
      <Page
        title={m("title")}
        lead={m("lead")}
        actions={
          <Button kind="quiet" onClick={reloadAll}>
            <RefreshCw size={14} aria-hidden />
            {m("refresh")}
          </Button>
        }
      >
        <Section title={m("providers")} note={modelNote}>
          {accounts.data?.model.error && (
            <p className="inline-error sys-note-bar">{accounts.data.model.error}</p>
          )}
          {!accounts.data ? (
            accounts.error ? (
              <Empty action={<Button onClick={accounts.reload}>{m("retry")}</Button>}>
                <span className="inline-error">{accounts.error}</span>
              </Empty>
            ) : (
              <p className="quiet sys-note-bar">{m("loading")}</p>
            )
          ) : (
            <div className="items">
              {accounts.data.providers.map((entry) => {
                const badge = statusBadge(entry);
                const activeLogin = logins[entry.id] ?? null;
                const expiry = formatExpiry(entry.expires_at, lang);
                const metaParts: string[] = [];
                if (entry.account) metaParts.push(m("accountLabel", { account: entry.account }));
                if (expiry) metaParts.push(m("expiresAt", { time: expiry }));
                if (entry.renewable) metaParts.push(m("renewable"));
                if (entry.models.length > 0) {
                  metaParts.push(m("modelsCount", { count: entry.models.length }));
                }
                const canSignIn =
                  entry.flow !== "key" &&
                  !entry.terminal_only &&
                  (!activeLogin || activeLogin.state !== "pending");
                const canCodeSignIn =
                  entry.flow === "browser" &&
                  entry.terminal_only &&
                  !entry.vault &&
                  (!activeLogin || activeLogin.state !== "pending");

                return (
                  <div className="item sys-item" key={entry.id}>
                    <div className="item-main">
                      <div className="item-title">
                        <span title={entry.name}>{entry.name}</span>
                        <Badge>{flowLabel(entry.flow)}</Badge>
                        <Badge tone={badge.tone}>{badge.label}</Badge>
                        {entry.in_use && <Badge tone="live">{m("inUse")}</Badge>}
                        {entry.vault && <Badge>{m("vaultBacked")}</Badge>}
                        {entry.terminal_only && <Badge tone="off">{m("terminalOnly")}</Badge>}
                      </div>

                      {entry.description && <div className="item-detail">{entry.description}</div>}

                      {entry.flow === "key" && entry.key_env && (
                        <div className="item-detail">
                          {inlineCode(m("keyEnvHint", { env: entry.key_env }))}
                        </div>
                      )}

                      {entry.stored && !entry.can_sign_out && entry.flow === "device" && (
                        <div className="item-detail">{m("copilotReplaceHint")}</div>
                      )}

                      {metaParts.length > 0 && (
                        <div className="item-meta" title={metaParts.join(" · ")}>
                          {metaParts.join(" · ")}
                        </div>
                      )}

                      {entry.error && <p className="inline-error">{entry.error}</p>}

                      {entry.terminal_only && entry.command && (
                        <div className="sys-panel">
                          <p>
                            {entry.vault ? m("terminalVaultHint") : m("terminalCodeHint")}
                          </p>
                          <CommandStrip command={entry.command} />
                        </div>
                      )}

                      {activeLogin && (
                        <ActiveLoginPanel
                          login={activeLogin}
                          onCompleteCode={(code) => completeCodeLogin(activeLogin, code)}
                          onCancel={() => cancelLogin(activeLogin)}
                          onDismiss={() =>
                            setLogins((prev) => {
                              const next = { ...prev };
                              delete next[entry.id];
                              return next;
                            })
                          }
                        />
                      )}
                    </div>

                    <div className="item-actions">
                      {canSignIn && (
                        <Button kind="plain" onClick={() => startLogin(entry)}>
                          {entry.stored ? m("signInAgain") : m("signIn")}
                        </Button>
                      )}
                      {canCodeSignIn && (
                        <Button kind="plain" onClick={() => startCodeLogin(entry)}>
                          {entry.stored ? m("signInAgain") : m("signInWithCode")}
                        </Button>
                      )}
                      {entry.stored && entry.can_sign_out && (
                        <Button kind="danger" onClick={() => signOut(entry)}>
                          {m("signOut")}
                        </Button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Section>

        <Section
          title={m("vault")}
          note={inlineCode(m("vaultNote"))}
          actions={
            vaultWritable ? (
              <div className="sys-panel-actions">
                {vaultData?.web_unlocked && (
                  <Button kind="quiet" onClick={() => void lockVault()}>
                    <Lock size={14} aria-hidden />
                    {m("vaultLock")}
                  </Button>
                )}
                <Button kind="plain" onClick={() => setVaultDialog({ mode: "add" })}>
                  <Plus size={14} aria-hidden />
                  {m("addEntry")}
                </Button>
              </div>
            ) : undefined
          }
        >
          {!vaultData ? (
            vault.error ? (
              <Empty action={<Button onClick={vault.reload}>{m("retry")}</Button>}>
                <span className="inline-error">{vault.error}</span>
              </Empty>
            ) : (
              <p className="quiet sys-note-bar">{m("vaultLoading")}</p>
            )
          ) : (
            <>
              <div className="item sys-item">
                <div className="item-main">
                  <div className="item-title">
                    <span className="mono" title={vaultData.path}>
                      {shortPath(vaultData.path, home)}
                    </span>
                    <Badge
                      tone={
                        vaultData.state === "unlocked"
                          ? "plain"
                          : vaultData.error
                            ? "warn"
                            : "off"
                      }
                    >
                      {vaultData.state === "unlocked"
                        ? m("vaultUnlocked")
                        : vaultData.state === "locked"
                          ? m("vaultLocked")
                          : m("vaultMissing")}
                    </Badge>
                    {vaultData.backend && (
                      <Badge>
                        {vaultData.backend === "keychain"
                          ? m("backendKeychain")
                          : m("backendPassphrase")}
                      </Badge>
                    )}
                  </div>
                  {vaultData.error && <p className="inline-error">{vaultData.error}</p>}
                  {vaultData.configured &&
                    vaultData.backend === "passphrase" &&
                    vaultData.state === "locked" && (
                      <div className="sys-panel" data-tone="live">
                        <div className="sys-panel-head">
                          <span className="sys-panel-title">{m("vaultUnlockTitle")}</span>
                        </div>
                        <p>{m("vaultUnlockHint")}</p>
                        <form
                          className="sys-code-form"
                          onSubmit={(event) => {
                            event.preventDefault();
                            void unlockVault();
                          }}
                        >
                          <input
                            type="password"
                            value={passphrase}
                            autoComplete="off"
                            placeholder={m("vaultPassphrasePlaceholder")}
                            aria-label={m("vaultUnlockTitle")}
                            onChange={(event) => setPassphrase(event.target.value)}
                          />
                          <Button
                            kind="decide"
                            type="submit"
                            busy={unlockingVault}
                            disabled={!passphrase || unlockingVault}
                          >
                            <Unlock size={13} aria-hidden />
                            {m("vaultUnlock")}
                          </Button>
                        </form>
                      </div>
                    )}
                  {(!vaultData.configured || vaultData.terminal_only) && (
                    <div className="sys-panel">
                      <p>
                        {!vaultData.configured
                          ? m("vaultMissingText")
                          : vaultData.backend === "passphrase"
                            ? m("vaultPassphraseText")
                            : m("vaultLockedText")}
                      </p>
                      <CommandStrip command={vaultData.command} />
                    </div>
                  )}
                </div>
              </div>

              {vaultWritable &&
                (vaultData.entries && vaultData.entries.length > 0 ? (
                  <div className="items">
                    {vaultData.entries.map((entry) => (
                      <div className="item sys-item" key={entry.name}>
                        <div className="item-main">
                          <div className="item-title" data-mono>
                            <span title={entry.name}>{entry.name}</span>
                            <Badge>{m("rev", { n: entry.revision })}</Badge>
                          </div>
                          <div className="item-meta" title={entry.uri}>
                            {entry.uri}
                          </div>
                        </div>
                        <div className="item-actions">
                          <button
                            type="button"
                            className="icon-btn"
                            aria-label={m("copyUri")}
                            title={m("copyUri")}
                            onClick={() => void copyText(entry.uri)}
                          >
                            <Copy size={14} aria-hidden />
                          </button>
                          <Button
                            kind="plain"
                            onClick={() => setVaultDialog({ mode: "replace", entry })}
                          >
                            {m("replaceEntry")}
                          </Button>
                          <Button kind="danger" onClick={() => deleteVaultEntry(entry)}>
                            {m("deleteEntry")}
                          </Button>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <Empty
                    action={
                      <Button kind="plain" onClick={() => setVaultDialog({ mode: "add" })}>
                        <Plus size={14} aria-hidden />
                        {m("addEntry")}
                      </Button>
                    }
                  >
                    {inlineCode(m("vaultEmpty"))}
                  </Empty>
                ))}
            </>
          )}
        </Section>
      </Page>

      {vaultDialog && (
        <VaultEntryDialog
          target={vaultDialog}
          onClose={() => setVaultDialog(null)}
          onSaved={vault.reload}
        />
      )}
    </div>
  );
}
