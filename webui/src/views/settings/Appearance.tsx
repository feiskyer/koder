import { Check, Copy, Moon, RotateCcw, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { setPrefs, usePrefs } from "../../core/prefs";
import {
  ACCENT_PRESETS,
  DARK_THEMES,
  DEFAULT_THEME_CONFIG,
  LIGHT_THEMES,
  parseThemeConfigJson,
  resetThemeConfig,
  selectTheme,
  serializeThemeConfig,
  updateThemeConfig,
  useResolvedTheme,
  useThemeConfig,
  type DarkThemeId,
  type LightThemeId,
  type ThemeContrast,
  type ThemeMode,
  type ThemeSpec,
} from "../../core/theme";
import { defineMessages, setLang, useLang, type Lang } from "../../i18n";
import { Badge, Button, Page, Row, Section, Segmented, Select, Toggle, toast } from "../../ui/form";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    appearance: "Appearance",
    appearanceLead: "How this client looks. Theme and layout choices are saved in `~/.koder/web.json` and follow you across browsers.",
    themeSection: "Theme",
    themeSectionNote: "Curated light and dark palettes inspired by modern agentic development environments.",
    mode: "Color mode",
    modeSystem: "System",
    modeLight: "Light",
    modeDark: "Dark",
    pairing: "System day / night pair",
    pairingHint: "Automatically switches between these light and dark themes when your system appearance changes.",
    lightPair: "Day (Light)",
    darkPair: "Night (Dark)",
    lightThemes: "Light themes",
    darkThemes: "Dark themes",
    activeLight: "Light",
    activeDark: "Dark",
    dayBadge: "Day",
    nightBadge: "Night",
    configSection: "Theme configuration",
    configSectionNote: "Fine-tune accent colour, contrast, or edit portable JSON token overrides.",
    reset: "Reset defaults",
    resetDone: "Theme configuration reset to defaults.",
    accent: "Accent colour",
    accentHint: "Overrides the primary highlight, active marks, and primary decision button.",
    accentDefault: "Theme default",
    accentCustom: "Custom",
    contrast: "Contrast",
    contrastHint: "Strengthens secondary text and hairline borders for bright displays.",
    contrastNormal: "Standard",
    contrastHigh: "High",
    jsonConfig: "JSON theme config",
    jsonHint: "Portable configuration supporting custom CSS token overrides (`--paper`, `--ink`, `--cinnabar`, `--gold`, `--syn-keyword`, etc.).",
    jsonToggle: "Edit or import JSON configuration",
    applyJson: "Apply JSON",
    copyJson: "Copy JSON",
    clearOverrides: "Clear overrides",
    jsonApplied: "Theme configuration applied.",
    jsonCopied: "Theme JSON copied to clipboard.",
    jsonCopyFailed: "Could not copy to clipboard.",
    interface: "Interface",
    language: "Language",
    fontSize: "Text size",
    small: "Small",
    normal: "Normal",
    large: "Large",
    width: "Reading width",
    narrow: "Narrow",
    wide: "Wide",
    density: "Spacing",
    comfortable: "Comfortable",
    compact: "Compact",
    transcript: "Transcript",
    detail: "Work shown",
    detailHint: "Compact keeps the answer and folds the steps; verbose opens every step and its output.",
    detailCompact: "Compact",
    detailNormal: "Normal",
    detailThinking: "Thinking",
    detailVerbose: "Verbose",
    wrap: "Wrap long code lines",
  },
  {
    appearance: "外观",
    appearanceLead: "此客户端的视觉样式。主题与排版配置保存在 `~/.koder/web.json` 中，并跨浏览器同步。",
    themeSection: "主题配色",
    themeSectionNote: "参考主流 ADE 与开发者工具精选的亮色与暗色主题。",
    mode: "色彩模式",
    modeSystem: "跟随系统",
    modeLight: "亮色",
    modeDark: "暗色",
    pairing: "跟随系统日夜配对",
    pairingHint: "跟随操作系统深浅色自动切换对应的亮色与暗色主题。",
    lightPair: "日间（亮色）",
    darkPair: "夜间（暗色）",
    lightThemes: "亮色调",
    darkThemes: "暗色调",
    activeLight: "亮色",
    activeDark: "暗色",
    dayBadge: "日间",
    nightBadge: "夜间",
    configSection: "主题配置",
    configSectionNote: "自定义强调色、对比度，或通过 JSON 配置导入导出与微调配色变量。",
    reset: "恢复默认",
    resetDone: "已恢复默认主题配置。",
    accent: "强调色",
    accentHint: "覆盖主高亮色、用户发言标记与主操作按钮颜色。",
    accentDefault: "跟随主题",
    accentCustom: "自定义",
    contrast: "对比度",
    contrastHint: "增强次要文字与边框线条的清晰度，适合强光屏幕与高可读性需求。",
    contrastNormal: "标准",
    contrastHigh: "高对比",
    jsonConfig: "JSON 主题配置",
    jsonHint: "可移植的 JSON 配置，支持覆盖 CSS 配色变量（如 `--paper`、`--ink`、`--cinnabar`、`--gold`、`--syn-keyword` 等）。",
    jsonToggle: "展开编辑或导入 JSON 配置",
    applyJson: "应用配置",
    copyJson: "复制 JSON",
    clearOverrides: "清除变量覆盖",
    jsonApplied: "主题配置已应用。",
    jsonCopied: "已复制主题 JSON 配置。",
    jsonCopyFailed: "无法复制到剪贴板。",
    interface: "排版与布局",
    language: "语言",
    fontSize: "文字大小",
    small: "小",
    normal: "标准",
    large: "大",
    width: "阅读宽度",
    narrow: "窄",
    wide: "宽",
    density: "间距",
    comfortable: "宽松",
    compact: "紧凑",
    transcript: "转录",
    detail: "显示的工作量",
    detailHint: "精简只留回答并折叠步骤；详尽展开每一步及其输出。",
    detailCompact: "精简",
    detailNormal: "常规",
    detailThinking: "思考",
    detailVerbose: "详尽",
    wrap: "长代码行自动换行",
  },
);

function ThemeCard({
  spec,
  lang,
  active,
  pairedTag,
  accentOverride,
  onPick,
}: {
  spec: ThemeSpec;
  lang: Lang;
  active: boolean;
  pairedTag: string | null;
  accentOverride: string;
  onPick: () => void;
}) {
  const s = spec.swatches;
  const accent = active && accentOverride ? accentOverride : s.accent;
  const title = lang === "zh" ? spec.labelZh : spec.label;
  const desc = lang === "zh" ? spec.taglineZh : spec.tagline;
  return (
    <button
      type="button"
      role="radio"
      className="theme-card"
      aria-checked={active}
      data-active={active || undefined}
      onClick={onPick}
    >
      <div
        className="theme-preview"
        aria-hidden
        style={{
          background: s.paper,
          borderColor: s.rule,
        }}
      >
        <div
          className="theme-preview-nav"
          style={{
            background: s.paper2,
            borderRightColor: s.rule,
          }}
        >
          <span className="theme-preview-seal" style={{ background: accent }} />
          <span className="theme-preview-line" style={{ background: s.ink3, width: "78%" }} />
          <span className="theme-preview-line" style={{ background: s.paper3, width: "90%", height: 5 }} />
          <span className="theme-preview-line" style={{ background: s.ink3, width: "62%", opacity: 0.55 }} />
        </div>
        <div className="theme-preview-main">
          <div className="theme-preview-turn">
            <span className="theme-preview-mark" style={{ background: accent }} />
            <span className="theme-preview-line" style={{ background: s.ink, width: "74%" }} />
          </div>
          <div
            className="theme-preview-code"
            style={{
              background: s.paper2,
              borderColor: s.rule,
            }}
          >
            <span className="theme-preview-token" style={{ background: s.syn1, width: "26%" }} />
            <span className="theme-preview-token" style={{ background: s.syn2, width: "36%" }} />
            <span className="theme-preview-token" style={{ background: s.syn3, width: "22%" }} />
          </div>
          <div className="theme-preview-foot">
            <span className="theme-preview-dot" style={{ background: s.gold }} />
            <span className="theme-preview-line" style={{ background: s.ink2, width: "42%" }} />
            <span className="theme-preview-pill" style={{ background: accent }} />
          </div>
        </div>
      </div>
      <div className="theme-card-meta">
        <div className="theme-card-head">
          <span className="theme-card-name" title={title}>
            {title}
          </span>
          {active ? (
            <span className="theme-card-check" aria-hidden>
              <Check size={12} strokeWidth={2.5} />
            </span>
          ) : pairedTag ? (
            <span className="theme-card-tag">{pairedTag}</span>
          ) : null}
        </div>
        <span className="theme-card-desc" title={desc}>
          {desc}
        </span>
      </div>
    </button>
  );
}

export function Appearance() {
  const lang = useLang();
  const config = useThemeConfig();
  const resolved = useResolvedTheme();
  const prefs = usePrefs();

  const serialized = serializeThemeConfig(config);
  const [jsonDraft, setJsonDraft] = useState(serialized);
  const [jsonError, setJsonError] = useState<string | null>(null);

  useEffect(() => {
    setJsonDraft(serialized);
    setJsonError(null);
  }, [serialized]);

  const isCustomConfig =
    config.mode !== DEFAULT_THEME_CONFIG.mode ||
    config.lightTheme !== DEFAULT_THEME_CONFIG.lightTheme ||
    config.darkTheme !== DEFAULT_THEME_CONFIG.darkTheme ||
    config.accent !== DEFAULT_THEME_CONFIG.accent ||
    config.contrast !== DEFAULT_THEME_CONFIG.contrast ||
    Object.keys(config.overrides).length > 0;

  const activeThemeLabel = lang === "zh" ? resolved.spec.labelZh : resolved.spec.label;
  const polarityLabel = m(resolved.polarity === "dark" ? "activeDark" : "activeLight");
  const overrideCount = Object.keys(config.overrides).length;

  const applyJson = () => {
    const result = parseThemeConfigJson(jsonDraft);
    if ("error" in result) {
      setJsonError(result.error);
      return;
    }
    setJsonError(null);
    updateThemeConfig(result.config);
    toast(m("jsonApplied"));
  };

  const copyJson = async () => {
    try {
      await navigator.clipboard.writeText(serialized);
      toast(m("jsonCopied"));
    } catch {
      toast(m("jsonCopyFailed"), "error");
    }
  };

  return (
    <Page title={m("appearance")} lead={inlineCode(m("appearanceLead"))}>
      <Section
        title={m("themeSection")}
        note={m("themeSectionNote")}
        actions={
          <Badge tone="live">
            {resolved.polarity === "dark" ? <Moon size={11} aria-hidden /> : <Sun size={11} aria-hidden />}
            {activeThemeLabel} · {polarityLabel}
          </Badge>
        }
      >
        <Row label={m("mode")}>
          <Segmented<ThemeMode>
            value={config.mode}
            label={m("mode")}
            options={[
              { value: "system", label: m("modeSystem") },
              { value: "light", label: m("modeLight") },
              { value: "dark", label: m("modeDark") },
            ]}
            onChange={(mode) => updateThemeConfig({ mode })}
          />
        </Row>

        {config.mode === "system" && (
          <Row label={m("pairing")} hint={m("pairingHint")} stack>
            <div className="theme-pair">
              <label className="theme-pair-field">
                <span>
                  <Sun size={12} aria-hidden />
                  {m("lightPair")}
                </span>
                <Select<LightThemeId>
                  value={config.lightTheme}
                  label={m("lightPair")}
                  options={LIGHT_THEMES.map((item) => ({
                    value: item.id,
                    label: lang === "zh" ? item.labelZh : item.label,
                  }))}
                  onChange={(lightTheme) => updateThemeConfig({ lightTheme })}
                />
              </label>
              <label className="theme-pair-field">
                <span>
                  <Moon size={12} aria-hidden />
                  {m("darkPair")}
                </span>
                <Select<DarkThemeId>
                  value={config.darkTheme}
                  label={m("darkPair")}
                  options={DARK_THEMES.map((item) => ({
                    value: item.id,
                    label: lang === "zh" ? item.labelZh : item.label,
                  }))}
                  onChange={(darkTheme) => updateThemeConfig({ darkTheme })}
                />
              </label>
            </div>
          </Row>
        )}

        <Row
          label={
            <span className="theme-group-heading">
              <Sun size={13} aria-hidden />
              {m("lightThemes")}
              <span className="theme-group-count">{LIGHT_THEMES.length}</span>
            </span>
          }
          stack
        >
          <div className="theme-grid" role="radiogroup" aria-label={m("lightThemes")}>
            {LIGHT_THEMES.map((spec) => {
              const isCurrent = resolved.themeId === spec.id;
              const isPaired = config.mode === "system" && config.lightTheme === spec.id && !isCurrent;
              return (
                <ThemeCard
                  key={spec.id}
                  spec={spec}
                  lang={lang}
                  active={isCurrent}
                  pairedTag={isPaired ? m("dayBadge") : null}
                  accentOverride={config.accent}
                  onPick={() => selectTheme(spec.id)}
                />
              );
            })}
          </div>
        </Row>

        <Row
          label={
            <span className="theme-group-heading">
              <Moon size={13} aria-hidden />
              {m("darkThemes")}
              <span className="theme-group-count">{DARK_THEMES.length}</span>
            </span>
          }
          stack
        >
          <div className="theme-grid" role="radiogroup" aria-label={m("darkThemes")}>
            {DARK_THEMES.map((spec) => {
              const isCurrent = resolved.themeId === spec.id;
              const isPaired = config.mode === "system" && config.darkTheme === spec.id && !isCurrent;
              return (
                <ThemeCard
                  key={spec.id}
                  spec={spec}
                  lang={lang}
                  active={isCurrent}
                  pairedTag={isPaired ? m("nightBadge") : null}
                  accentOverride={config.accent}
                  onPick={() => selectTheme(spec.id)}
                />
              );
            })}
          </div>
        </Row>
      </Section>

      <Section
        title={m("configSection")}
        note={m("configSectionNote")}
        actions={
          <Button
            kind="quiet"
            disabled={!isCustomConfig}
            onClick={() => {
              resetThemeConfig();
              toast(m("resetDone"));
            }}
          >
            <RotateCcw size={13} aria-hidden />
            {m("reset")}
          </Button>
        }
      >
        <Row label={m("accent")} hint={m("accentHint")} stack>
          <div className="accent-swatches" role="radiogroup" aria-label={m("accent")}>
            <button
              type="button"
              role="radio"
              className="accent-chip"
              aria-checked={!config.accent}
              data-active={!config.accent || undefined}
              onClick={() => updateThemeConfig({ accent: "" })}
            >
              <span className="accent-dot" style={{ background: resolved.spec.swatches.accent }} />
              <span>{m("accentDefault")}</span>
            </button>
            {ACCENT_PRESETS.map((preset) => {
              const selected = config.accent === preset.hex;
              const label = lang === "zh" ? preset.labelZh : preset.label;
              return (
                <button
                  key={preset.id}
                  type="button"
                  role="radio"
                  className="accent-swatch"
                  title={`${label} (${preset.hex})`}
                  aria-label={label}
                  aria-checked={selected}
                  data-active={selected || undefined}
                  style={{ "--swatch": preset.hex } as React.CSSProperties}
                  onClick={() => updateThemeConfig({ accent: preset.hex })}
                >
                  {selected && <Check size={12} strokeWidth={2.75} aria-hidden />}
                </button>
              );
            })}
            <label
              className="accent-custom"
              data-active={
                (Boolean(config.accent) && !ACCENT_PRESETS.some((p) => p.hex === config.accent)) || undefined
              }
            >
              <input
                type="color"
                aria-label={m("accentCustom")}
                value={config.accent || resolved.spec.swatches.accent}
                onChange={(event) => updateThemeConfig({ accent: event.target.value })}
              />
              <span>{config.accent ? config.accent : m("accentCustom")}</span>
            </label>
          </div>
        </Row>

        <Row label={m("contrast")} hint={m("contrastHint")}>
          <Segmented<ThemeContrast>
            value={config.contrast}
            label={m("contrast")}
            options={[
              { value: "normal", label: m("contrastNormal") },
              { value: "high", label: m("contrastHigh") },
            ]}
            onChange={(contrast) => updateThemeConfig({ contrast })}
          />
        </Row>

        <Row
          label={m("jsonConfig")}
          hint={inlineCode(m("jsonHint"))}
          code="~/.koder/web.json › themeConfig"
          error={jsonError}
          stack
        >
          <details className="theme-json-details">
            <summary>
              <span>{m("jsonToggle")}</span>
              {overrideCount > 0 && <Badge tone="live">{overrideCount}</Badge>}
            </summary>
            <div className="theme-json-body">
              <textarea
                className="input textarea theme-json-editor"
                data-mono
                rows={9}
                spellCheck={false}
                aria-label={m("jsonConfig")}
                value={jsonDraft}
                onChange={(event) => {
                  setJsonDraft(event.target.value);
                  if (jsonError) setJsonError(null);
                }}
              />
              <div className="theme-json-actions">
                <Button kind="decide" disabled={jsonDraft.trim() === serialized.trim()} onClick={applyJson}>
                  {m("applyJson")}
                </Button>
                <Button onClick={() => void copyJson()}>
                  <Copy size={13} aria-hidden />
                  {m("copyJson")}
                </Button>
                {overrideCount > 0 && (
                  <Button kind="quiet" onClick={() => updateThemeConfig({ overrides: {} })}>
                    {m("clearOverrides")}
                  </Button>
                )}
              </div>
            </div>
          </details>
        </Row>
      </Section>

      <Section title={m("interface")}>
        <Row label={m("language")}>
          <Segmented<Lang>
            value={lang}
            label={m("language")}
            options={[
              { value: "en", label: "English" },
              { value: "zh", label: "简体中文" },
            ]}
            onChange={setLang}
          />
        </Row>
        <Row label={m("fontSize")}>
          <Segmented
            value={prefs.fontSize}
            label={m("fontSize")}
            options={[
              { value: "small", label: m("small") },
              { value: "normal", label: m("normal") },
              { value: "large", label: m("large") },
            ]}
            onChange={(fontSize) => setPrefs({ fontSize })}
          />
        </Row>
        <Row label={m("width")}>
          <Segmented
            value={prefs.width}
            label={m("width")}
            options={[
              { value: "narrow", label: m("narrow") },
              { value: "normal", label: m("normal") },
              { value: "wide", label: m("wide") },
            ]}
            onChange={(width) => setPrefs({ width })}
          />
        </Row>
        <Row label={m("density")}>
          <Segmented
            value={prefs.density}
            label={m("density")}
            options={[
              { value: "comfortable", label: m("comfortable") },
              { value: "compact", label: m("compact") },
            ]}
            onChange={(density) => setPrefs({ density })}
          />
        </Row>
      </Section>

      <Section title={m("transcript")}>
        <Row label={m("detail")} hint={m("detailHint")} stack>
          <Segmented
            value={prefs.detail}
            label={m("detail")}
            options={[
              { value: "compact", label: m("detailCompact") },
              { value: "normal", label: m("detailNormal") },
              { value: "thinking", label: m("detailThinking") },
              { value: "verbose", label: m("detailVerbose") },
            ]}
            onChange={(detail) => setPrefs({ detail })}
          />
        </Row>
        <Row label={m("wrap")}>
          <Toggle checked={prefs.wrapCode} label={m("wrap")} onChange={(wrapCode) => setPrefs({ wrapCode })} />
        </Row>
      </Section>
    </Page>
  );
}
