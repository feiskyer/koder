// Installation facts, `koder doctor`, update lookup and live model check.

import { Check, Copy, RefreshCw } from "lucide-react";
import { useState } from "react";
import { shortPath } from "../../core/format";
import { errorText, http } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import "../../styles/settings-system.css";
import { Badge, Button, Empty, Page, Row, Section, toast, useResource } from "../../ui/form";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    title: "Diagnostics",
    lead: "Installation versions, runtime paths, gateway details and live health checks.",
    refresh: "Refresh",
    loading: "Collecting installation facts…",
    retry: "Try again",
    checks: "Checks",
    doctorLabel: "Health check",
    doctorHint: "Runs the same checks as `koder doctor` on this machine.",
    runDoctor: "Run doctor",
    running: "Running…",
    doctorShowRaw: "Show raw output",
    doctorHideRaw: "Hide raw output",
    copyOutput: "Copy output",
    copyCommand: "Copy command",
    copied: "Copied",
    copyFailed: "Could not copy to clipboard.",
    statusOk: "ok",
    statusFail: "failed",
    modelTestLabel: "Model connection",
    modelTestHint: "Sends one short test prompt through the configured model client.",
    runModelTest: "Test model connection",
    modelPassed: "connected",
    modelFailed: "failed",
    modelLatency: "{ms} ms",
    modelUnknown: "Not resolved",
    updateLabel: "Updates",
    updateHint: "Checks PyPI for a newer Koder release and detects the upgrade command.",
    checkUpdates: "Check for updates",
    updateAvailable: "update available",
    updateCurrent: "up to date",
    updateUnknown: "unavailable",
    updateVersions: "Current {current} · Latest {latest}",
    updateVersionsNoLatest: "Current {current}",
    updateChannel: "Install channel: {channel}",
    installation: "Installation",
    platform: "Platform",
    versions: "Versions",
    notInstalled: "not installed",
    gateway: "Gateway",
    gatewayUrl: "URL",
    gatewayListen: "Listening on",
    gatewayPid: "Process ID",
    gatewayCwd: "Working directory",
    paths: "Paths",
    present: "present",
    missing: "missing",
    kindFile: "file",
    kindDir: "directory",
    pathConfig: "Config file",
    pathSettings: "User settings",
    pathProjectSettings: "Project settings",
    pathDatabase: "Session database",
    pathLogs: "Logs directory",
    pathWorkerLogs: "Worker logs",
    pathCwd: "Working directory",
    pathPython: "Python executable",
  },
  {
    title: "诊断",
    lead: "安装版本、运行时路径、网关信息以及实时健康检查。",
    refresh: "刷新",
    loading: "正在收集安装信息…",
    retry: "重试",
    checks: "检查",
    doctorLabel: "健康检查",
    doctorHint: "在本机运行与 `koder doctor` 相同的检查。",
    runDoctor: "运行诊断",
    running: "运行中…",
    doctorShowRaw: "显示原始输出",
    doctorHideRaw: "隐藏原始输出",
    copyOutput: "复制输出",
    copyCommand: "复制命令",
    copied: "已复制",
    copyFailed: "无法复制到剪贴板。",
    statusOk: "正常",
    statusFail: "失败",
    modelTestLabel: "模型连接",
    modelTestHint: "通过当前配置的模型客户端发送一条简短的测试提示。",
    runModelTest: "测试模型连接",
    modelPassed: "已连通",
    modelFailed: "失败",
    modelLatency: "{ms} 毫秒",
    modelUnknown: "未解析",
    updateLabel: "版本更新",
    updateHint: "向 PyPI 查询是否有更新的 Koder 版本，并检测升级命令。",
    checkUpdates: "检查更新",
    updateAvailable: "有可用更新",
    updateCurrent: "已是最新",
    updateUnknown: "无法检查",
    updateVersions: "当前 {current} · 最新 {latest}",
    updateVersionsNoLatest: "当前 {current}",
    updateChannel: "安装渠道：{channel}",
    installation: "安装信息",
    platform: "平台",
    versions: "版本",
    notInstalled: "未安装",
    gateway: "网关",
    gatewayUrl: "访问地址",
    gatewayListen: "监听地址",
    gatewayPid: "进程 ID",
    gatewayCwd: "工作目录",
    paths: "路径",
    present: "存在",
    missing: "缺失",
    kindFile: "文件",
    kindDir: "目录",
    pathConfig: "配置文件",
    pathSettings: "用户设置",
    pathProjectSettings: "项目设置",
    pathDatabase: "会话数据库",
    pathLogs: "日志目录",
    pathWorkerLogs: "工作进程日志",
    pathCwd: "工作目录",
    pathPython: "Python 解释器",
  },
);

interface PathFact {
  id: string;
  path: string;
  kind: "file" | "directory";
  exists: boolean;
  size: number | null;
}

interface DiagnosticsData {
  versions: Record<string, string | null>;
  platform: {
    system: string;
    release: string;
    machine: string;
    summary: string;
  };
  paths: PathFact[];
  gateway: {
    url: string | null;
    host: string | null;
    port: number | null;
    pid: number;
    cwd: string;
  };
}

interface DoctorCheck {
  name: string;
  status: string;
  detail: string;
}

interface DoctorResult {
  checks: DoctorCheck[];
  output: string;
}

interface UpdateStatus {
  current: string;
  latest: string | null;
  available: boolean | null;
  reason: string | null;
  channel: string;
  command: string;
}

interface ModelTestResult {
  ok: boolean;
  model: string | null;
  latency_ms: number | null;
  error: string | null;
}

function formatBytes(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KiB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MiB`;
}

function pathLabel(id: string): string {
  switch (id) {
    case "config":
      return m("pathConfig");
    case "settings":
      return m("pathSettings");
    case "project_settings":
      return m("pathProjectSettings");
    case "database":
      return m("pathDatabase");
    case "logs":
      return m("pathLogs");
    case "worker_logs":
      return m("pathWorkerLogs");
    case "cwd":
      return m("pathCwd");
    case "python":
      return m("pathPython");
    default:
      return id;
  }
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

function CopyableCommand({ command }: { command: string }) {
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

export function Diagnostics({ home }: { home?: string }) {
  useLang();
  const resource = useResource(
    () => http.get<DiagnosticsData>("/api/diagnostics"),
    "diagnostics",
  );

  const [doctor, setDoctor] = useState<DoctorResult | null>(null);
  const [doctorError, setDoctorError] = useState<string | null>(null);
  const [doctorBusy, setDoctorBusy] = useState(false);
  const [showRawDoctor, setShowRawDoctor] = useState(false);

  const [update, setUpdate] = useState<UpdateStatus | null>(null);
  const [updateError, setUpdateError] = useState<string | null>(null);
  const [updateBusy, setUpdateBusy] = useState(false);

  const [modelTest, setModelTest] = useState<ModelTestResult | null>(null);
  const [modelTestError, setModelTestError] = useState<string | null>(null);
  const [modelTestBusy, setModelTestBusy] = useState(false);

  const runDoctor = async () => {
    setDoctorBusy(true);
    setDoctorError(null);
    try {
      setDoctor(await http.post<DoctorResult>("/api/diagnostics/doctor"));
    } catch (err) {
      setDoctorError(errorText(err));
    } finally {
      setDoctorBusy(false);
    }
  };

  const checkUpdates = async () => {
    setUpdateBusy(true);
    setUpdateError(null);
    try {
      setUpdate(await http.get<UpdateStatus>("/api/diagnostics/update", { refresh: 1 }));
    } catch (err) {
      setUpdateError(errorText(err));
    } finally {
      setUpdateBusy(false);
    }
  };

  const testModel = async () => {
    setModelTestBusy(true);
    setModelTestError(null);
    try {
      setModelTest(await http.post<ModelTestResult>("/api/diagnostics/model-test"));
    } catch (err) {
      setModelTestError(errorText(err));
    } finally {
      setModelTestBusy(false);
    }
  };

  const refreshAction = (
    <Button kind="quiet" onClick={resource.reload}>
      <RefreshCw size={14} aria-hidden />
      {m("refresh")}
    </Button>
  );

  if (!resource.data) {
    return (
      <div className="sys-page">
        <Page title={m("title")} lead={m("lead")} actions={refreshAction}>
          {resource.error ? (
            <Empty action={<Button onClick={resource.reload}>{m("retry")}</Button>}>
              <span className="inline-error">{resource.error}</span>
            </Empty>
          ) : (
            <p className="quiet">{m("loading")}</p>
          )}
        </Page>
      </div>
    );
  }

  const data = resource.data;
  const listenAddress =
    data.gateway.host && data.gateway.port !== null
      ? `${data.gateway.host}:${data.gateway.port}`
      : data.gateway.host ?? "—";

  return (
    <div className="sys-page">
      <Page title={m("title")} lead={m("lead")} actions={refreshAction}>
        <Section title={m("checks")}>
          <Row
            label={m("doctorLabel")}
            hint={inlineCode(m("doctorHint"))}
            error={doctorError}
            stack
          >
            <div className="sys-panel-actions">
              <Button kind="plain" busy={doctorBusy} onClick={runDoctor}>
                {doctorBusy ? m("running") : m("runDoctor")}
              </Button>
              {doctor?.output && (
                <>
                  <Button
                    kind="quiet"
                    onClick={() => setShowRawDoctor((prev) => !prev)}
                  >
                    {showRawDoctor ? m("doctorHideRaw") : m("doctorShowRaw")}
                  </Button>
                  <Button kind="quiet" onClick={() => void copyText(doctor.output)}>
                    <Copy size={14} aria-hidden />
                    {m("copyOutput")}
                  </Button>
                </>
              )}
            </div>

            {doctor && (
              <div className="items sys-stretch">
                {doctor.checks.map((check) => (
                  <div className="item sys-item" key={check.name}>
                    <div className="item-main">
                      <div className="item-title" data-mono>
                        <span title={check.name}>{check.name}</span>
                        <Badge tone={check.status === "ok" ? "plain" : "warn"}>
                          {check.status === "ok" ? m("statusOk") : m("statusFail")}
                        </Badge>
                      </div>
                      <div className="item-meta" title={check.detail}>
                        {check.detail}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {doctor && showRawDoctor && doctor.output && (
              <pre className="sys-pre sys-stretch">{doctor.output}</pre>
            )}
          </Row>

          <Row
            label={m("modelTestLabel")}
            hint={m("modelTestHint")}
            error={modelTestError}
            stack
          >
            <div className="sys-panel-actions">
              <Button kind="plain" busy={modelTestBusy} onClick={testModel}>
                {modelTestBusy ? m("running") : m("runModelTest")}
              </Button>
            </div>

            {modelTest && (
              <div
                className="sys-panel sys-stretch"
                data-tone={modelTest.ok ? undefined : "warn"}
              >
                <div className="sys-panel-head">
                  <div className="sys-panel-actions">
                    <Badge tone={modelTest.ok ? "plain" : "warn"}>
                      {modelTest.ok ? m("modelPassed") : m("modelFailed")}
                    </Badge>
                    <span className="mono">{modelTest.model ?? m("modelUnknown")}</span>
                  </div>
                  {modelTest.latency_ms !== null && (
                    <span className="mono num">
                      {m("modelLatency", { ms: modelTest.latency_ms })}
                    </span>
                  )}
                </div>
                {modelTest.error && <p className="inline-error">{modelTest.error}</p>}
              </div>
            )}
          </Row>

          <Row label={m("updateLabel")} hint={m("updateHint")} error={updateError} stack>
            <div className="sys-panel-actions">
              <Button kind="plain" busy={updateBusy} onClick={checkUpdates}>
                {updateBusy ? m("running") : m("checkUpdates")}
              </Button>
            </div>

            {update && (
              <div
                className="sys-panel sys-stretch"
                data-tone={update.available ? "live" : undefined}
              >
                <div className="sys-panel-head">
                  <div className="sys-panel-actions">
                    <Badge
                      tone={
                        update.available === true
                          ? "live"
                          : update.available === false
                            ? "plain"
                            : "off"
                      }
                    >
                      {update.available === true
                        ? m("updateAvailable")
                        : update.available === false
                          ? m("updateCurrent")
                          : m("updateUnknown")}
                    </Badge>
                    <span className="mono">
                      {update.latest
                        ? m("updateVersions", {
                            current: update.current,
                            latest: update.latest,
                          })
                        : m("updateVersionsNoLatest", { current: update.current })}
                    </span>
                  </div>
                  <span className="mono">{m("updateChannel", { channel: update.channel })}</span>
                </div>
                {update.reason && <p className="quiet">{update.reason}</p>}
                {update.command && <CopyableCommand command={update.command} />}
              </div>
            )}
          </Row>
        </Section>

        <Section title={m("installation")}>
          <div className="sys-facts">
            <div className="sys-fact">
              <span className="sys-fact-key">{m("platform")}</span>
              <span className="sys-fact-val mono">{data.platform.summary}</span>
            </div>
            {Object.entries(data.versions).map(([name, version]) => (
              <div className="sys-fact" key={name}>
                <span className="sys-fact-key mono">{name}</span>
                <span className="sys-fact-val mono">
                  {version ?? m("notInstalled")}
                </span>
              </div>
            ))}
          </div>
        </Section>

        <Section title={m("gateway")}>
          <div className="sys-facts">
            <div className="sys-fact">
              <span className="sys-fact-key">{m("gatewayUrl")}</span>
              <span className="sys-fact-val mono">{data.gateway.url ?? "—"}</span>
            </div>
            <div className="sys-fact">
              <span className="sys-fact-key">{m("gatewayListen")}</span>
              <span className="sys-fact-val mono">{listenAddress}</span>
            </div>
            <div className="sys-fact">
              <span className="sys-fact-key">{m("gatewayPid")}</span>
              <span className="sys-fact-val mono">{data.gateway.pid}</span>
            </div>
            <div className="sys-fact">
              <span className="sys-fact-key">{m("gatewayCwd")}</span>
              <span className="sys-fact-val mono" title={data.gateway.cwd}>
                {shortPath(data.gateway.cwd, home)}
              </span>
            </div>
          </div>
        </Section>

        <Section title={m("paths")}>
          <div className="items">
            {data.paths.map((item) => (
              <div className="item sys-item" key={item.id}>
                <div className="item-main">
                  <div className="item-title">
                    <span>{pathLabel(item.id)}</span>
                    <Badge tone={item.exists ? "plain" : "off"}>
                      {item.exists ? m("present") : m("missing")}
                    </Badge>
                    <Badge>{item.kind === "directory" ? m("kindDir") : m("kindFile")}</Badge>
                  </div>
                  <div className="item-meta" title={item.path}>
                    {shortPath(item.path, home)}
                    {item.size !== null ? ` · ${formatBytes(item.size)}` : ""}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </Section>
      </Page>
    </div>
  );
}
