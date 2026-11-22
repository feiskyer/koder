// Browser microphone dictation hook: captures 16 kHz mono 16-bit PCM WAV
// and transcribes via `POST /api/voice/transcribe`.

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, errorText, http } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";

export type DictationState = "idle" | "recording" | "transcribing";

export interface UseDictationOptions {
  cwd?: string | null;
  onTranscript: (text: string) => void;
}

export interface UseDictationResult {
  available: boolean;
  enabled: boolean;
  reason: string | null;
  state: DictationState;
  elapsed: number;
  error: string;
  start: () => Promise<void>;
  stop: () => Promise<void>;
  cancel: () => void;
  toggle: () => Promise<void>;
}

interface VoiceStatusResponse {
  enabled: boolean;
  provider: string | null;
  model: string | null;
  available: boolean;
  reason: string | null;
}

interface TranscribeResponse {
  text: string;
  provider?: string;
  model?: string | null;
}

const TARGET_SAMPLE_RATE = 16000;
// Keep clips safely below the server's 15 MB WAV limit (~8 min at 16 kHz mono 16-bit PCM).
const MAX_RECORDING_SECONDS = 450;
const MIN_CAPTURE_SAMPLES = 800; // 50 ms at 16 kHz

const m = defineMessages(
  {
    browserUnsupported:
      "Microphone capture is unavailable in this browser context. Open Koder over localhost or HTTPS.",
    unavailable: "Voice dictation is not available. Enable and configure it in Settings › Voice.",
    permissionDenied: "Microphone access was denied. Allow microphone permission for this site and try again.",
    noMicrophone: "No microphone was found on this device.",
    captureFailed: "Could not start microphone capture: {error}",
    emptyCapture: "No audio was captured.",
    emptyTranscript: "No speech was recognized.",
    decodeFailed: "Could not encode recorded audio as WAV.",
  },
  {
    browserUnsupported: "当前浏览器环境不支持麦克风录音，请通过 localhost 或 HTTPS 打开 Koder。",
    unavailable: "语音听写当前不可用，请在“设置 › 语音”中启用并配置。",
    permissionDenied: "麦克风权限被拒绝，请在浏览器中允许本站使用麦克风后重试。",
    noMicrophone: "未检测到可用的麦克风设备。",
    captureFailed: "无法启动麦克风录音：{error}",
    emptyCapture: "未采集到音频。",
    emptyTranscript: "未识别到语音内容。",
    decodeFailed: "无法将录音编码为 WAV 格式。",
  },
);

type AudioContextCtor = typeof AudioContext;

function getAudioContextCtor(): AudioContextCtor | null {
  if (typeof window === "undefined") return null;
  const win = window as Window & { webkitAudioContext?: AudioContextCtor };
  return window.AudioContext ?? win.webkitAudioContext ?? null;
}

function hasBrowserCapture(): boolean {
  return (
    typeof navigator !== "undefined" &&
    Boolean(navigator.mediaDevices?.getUserMedia) &&
    getAudioContextCtor() !== null
  );
}

/* Audio processing & WAV encoding ------------------------------------------- */

function concatFloat32(chunks: Float32Array[], totalLength: number): Float32Array {
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
}

function mixToMono(buffer: AudioBuffer): Float32Array {
  if (buffer.numberOfChannels === 1) {
    return new Float32Array(buffer.getChannelData(0));
  }
  const length = buffer.length;
  const channels = buffer.numberOfChannels;
  const mono = new Float32Array(length);
  for (let ch = 0; ch < channels; ch += 1) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < length; i += 1) {
      mono[i] += data[i] / channels;
    }
  }
  return mono;
}

/** Resample mono Float32 PCM to `targetRate` using box averaging when downsampling. */
function resampleMono(samples: Float32Array, sourceRate: number, targetRate: number): Float32Array {
  if (sourceRate === targetRate || samples.length === 0) return samples;
  const ratio = sourceRate / targetRate;
  const outLength = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLength);

  if (sourceRate > targetRate) {
    for (let i = 0; i < outLength; i += 1) {
      const start = Math.floor(i * ratio);
      const end = Math.min(samples.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j += 1) sum += samples[j];
      out[i] = sum / (end - start);
    }
    return out;
  }

  for (let i = 0; i < outLength; i += 1) {
    const pos = i * ratio;
    const left = Math.floor(pos);
    const right = Math.min(samples.length - 1, left + 1);
    const frac = pos - left;
    out[i] = samples[left] * (1 - frac) + samples[right] * frac;
  }
  return out;
}

function writeAscii(view: DataView, offset: number, text: string) {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

/** Encode mono Float32 samples into a standard 16-bit PCM RIFF/WAVE byte buffer. */
function encodeWav16kMono(samples: Float32Array, sampleRate: number): Uint8Array {
  const resampled = resampleMono(samples, sampleRate, TARGET_SAMPLE_RATE);
  const dataBytes = resampled.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, TARGET_SAMPLE_RATE, true);
  view.setUint32(28, TARGET_SAMPLE_RATE * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < resampled.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, resampled[i]));
    view.setInt16(offset, clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff), true);
    offset += 2;
  }
  return new Uint8Array(buffer);
}

/** Encode bytes to standard base64 in safe chunks without call-stack limits. */
function bytesToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x4000;
  const chunks: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const end = Math.min(i + chunkSize, bytes.length);
    let part = "";
    for (let j = i; j < end; j += 1) {
      part += String.fromCharCode(bytes[j]);
    }
    chunks.push(part);
  }
  return btoa(chunks.join(""));
}

function stopStream(stream: MediaStream | null) {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // Ignore already-ended tracks.
    }
  }
}

/* Active capture handle ----------------------------------------------------- */

interface CaptureHandle {
  stop: () => Promise<Uint8Array | null>;
  cancel: () => void;
}

async function beginPcmCapture(stream: MediaStream): Promise<CaptureHandle> {
  const AudioCtx = getAudioContextCtor();
  if (!AudioCtx) {
    stopStream(stream);
    throw new Error(m("browserUnsupported"));
  }

  let ctx: AudioContext;
  try {
    ctx = new AudioCtx({ sampleRate: TARGET_SAMPLE_RATE });
  } catch {
    ctx = new AudioCtx();
  }
  if (ctx.state === "suspended") {
    await ctx.resume();
  }

  // Primary path: direct PCM capture via AudioContext -> guaranteed valid 16 kHz WAV.
  if (typeof ctx.createScriptProcessor === "function") {
    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(4096, 1, 1);
    const mute = ctx.createGain();
    mute.gain.value = 0;

    const chunks: Float32Array[] = [];
    let totalSamples = 0;
    let closed = false;

    processor.onaudioprocess = (event: AudioProcessingEvent) => {
      if (closed) return;
      const input = event.inputBuffer.getChannelData(0);
      if (input.length === 0) return;
      const copy = new Float32Array(input.length);
      copy.set(input);
      chunks.push(copy);
      totalSamples += copy.length;
    };

    source.connect(processor);
    processor.connect(mute);
    mute.connect(ctx.destination);

    const teardown = () => {
      if (closed) return;
      closed = true;
      processor.onaudioprocess = null;
      try {
        source.disconnect();
        processor.disconnect();
        mute.disconnect();
      } catch {
        // Ignore disconnect errors on already-torn-down graphs.
      }
      stopStream(stream);
      void ctx.close().catch(() => undefined);
    };

    return {
      stop: async () => {
        const sampleRate = ctx.sampleRate || TARGET_SAMPLE_RATE;
        teardown();
        const minSamples = Math.round((MIN_CAPTURE_SAMPLES / TARGET_SAMPLE_RATE) * sampleRate);
        if (totalSamples < minSamples) return null;
        const merged = concatFloat32(chunks, totalSamples);
        return encodeWav16kMono(merged, sampleRate);
      },
      cancel: () => {
        teardown();
        chunks.length = 0;
      },
    };
  }

  // Fallback path: MediaRecorder decoded into PCM via AudioContext.decodeAudioData -> WAV.
  if (typeof MediaRecorder === "undefined") {
    stopStream(stream);
    void ctx.close().catch(() => undefined);
    throw new Error(m("browserUnsupported"));
  }

  const recorder = new MediaRecorder(stream);
  const blobs: Blob[] = [];
  recorder.ondataavailable = (event: BlobEvent) => {
    if (event.data && event.data.size > 0) blobs.push(event.data);
  };
  recorder.start(250);

  return {
    stop: async () => {
      await new Promise<void>((resolve) => {
        if (recorder.state === "inactive") {
          resolve();
          return;
        }
        recorder.onstop = () => resolve();
        recorder.stop();
      });
      stopStream(stream);
      try {
        if (blobs.length === 0) return null;
        const mergedBlob = new Blob(blobs, { type: recorder.mimeType || "audio/webm" });
        const arrayBuffer = await mergedBlob.arrayBuffer();
        if (arrayBuffer.byteLength === 0) return null;
        const decoded = await ctx.decodeAudioData(arrayBuffer);
        const mono = mixToMono(decoded);
        if (mono.length < MIN_CAPTURE_SAMPLES) return null;
        return encodeWav16kMono(mono, decoded.sampleRate);
      } catch {
        throw new Error(m("decodeFailed"));
      } finally {
        void ctx.close().catch(() => undefined);
      }
    },
    cancel: () => {
      try {
        if (recorder.state !== "inactive") recorder.stop();
      } catch {
        // Ignore stop error during cancel.
      }
      stopStream(stream);
      void ctx.close().catch(() => undefined);
    },
  };
}

async function postTranscribe(
  wavBytes: Uint8Array,
  cwd: string | null | undefined,
  signal: AbortSignal,
): Promise<string> {
  const payload: Record<string, string> = {
    audio: bytesToBase64(wavBytes),
    mime: "audio/wav",
  };
  if (cwd) payload.cwd = cwd;

  const response = await fetch("/api/voice/transcribe", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  let body: (TranscribeResponse & { error?: string }) | null = null;
  try {
    body = (await response.json()) as TranscribeResponse & { error?: string };
  } catch {
    body = null;
  }
  if (!response.ok) {
    throw new ApiError(response.status, body?.error ?? response.statusText);
  }
  return (body?.text ?? "").trim();
}

function formatMicError(failure: unknown): string {
  if (failure instanceof DOMException) {
    if (failure.name === "NotAllowedError" || failure.name === "PermissionDeniedError") {
      return m("permissionDenied");
    }
    if (failure.name === "NotFoundError" || failure.name === "DevicesNotFoundError") {
      return m("noMicrophone");
    }
  }
  return m("captureFailed", { error: errorText(failure) });
}

/* Hook ---------------------------------------------------------------------- */

export function useDictation({ cwd, onTranscript }: UseDictationOptions): UseDictationResult {
  useLang();
  const [status, setStatus] = useState<VoiceStatusResponse | null>(null);
  const [state, setState] = useState<DictationState>("idle");
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState("");

  const stateRef = useRef<DictationState>("idle");
  const generationRef = useRef(0);
  const captureRef = useRef<CaptureHandle | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const timerRef = useRef<number | null>(null);
  const startedAtRef = useRef(0);
  const onTranscriptRef = useRef(onTranscript);
  const cwdRef = useRef(cwd);

  onTranscriptRef.current = onTranscript;
  cwdRef.current = cwd;

  const setDictationState = useCallback((next: DictationState) => {
    stateRef.current = next;
    setState(next);
  }, []);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const fetchStatus = useCallback(async () => {
    try {
      const value = await http.get<VoiceStatusResponse>("/api/voice");
      setStatus(value);
    } catch {
      setStatus({ enabled: false, provider: null, model: null, available: false, reason: null });
    }
  }, []);

  useEffect(() => {
    void fetchStatus();
    const onFocus = () => {
      if (stateRef.current === "idle") void fetchStatus();
    };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [fetchStatus]);

  const browserSupported = hasBrowserCapture();
  const enabled = Boolean(status?.enabled);
  const available = Boolean(status?.available && browserSupported);
  const reason = !status
    ? null
    : status.available && !browserSupported
      ? m("browserUnsupported")
      : status.reason;

  const cancel = useCallback(() => {
    generationRef.current += 1;
    clearTimer();
    abortRef.current?.abort();
    abortRef.current = null;
    captureRef.current?.cancel();
    captureRef.current = null;
    setElapsed(0);
    setError("");
    setDictationState("idle");
  }, [clearTimer, setDictationState]);

  // Always release mic and pending requests when the consumer unmounts.
  useEffect(() => cancel, [cancel]);

  const stop = useCallback(async () => {
    if (stateRef.current !== "recording") return;
    const handle = captureRef.current;
    captureRef.current = null;
    clearTimer();

    if (!handle) {
      setElapsed(0);
      setDictationState("idle");
      return;
    }

    const mine = generationRef.current;
    setDictationState("transcribing");

    try {
      const wavBytes = await handle.stop();
      if (mine !== generationRef.current) return;
      if (!wavBytes || wavBytes.byteLength <= 44) {
        setError(m("emptyCapture"));
        return;
      }

      const controller = new AbortController();
      abortRef.current = controller;
      const text = await postTranscribe(wavBytes, cwdRef.current, controller.signal);
      if (mine !== generationRef.current) return;

      if (!text) {
        setError(m("emptyTranscript"));
        return;
      }
      setError("");
      onTranscriptRef.current(text);
    } catch (failure) {
      if (mine !== generationRef.current) return;
      if (failure instanceof DOMException && failure.name === "AbortError") return;
      setError(errorText(failure));
    } finally {
      if (mine === generationRef.current) {
        abortRef.current = null;
        setElapsed(0);
        setDictationState("idle");
      }
    }
  }, [clearTimer, setDictationState]);

  const stopRef = useRef(stop);
  stopRef.current = stop;

  const start = useCallback(async () => {
    if (stateRef.current !== "idle") return;
    setError("");

    if (!browserSupported) {
      setError(m("browserUnsupported"));
      return;
    }
    if (status && !status.available) {
      setError(status.reason || m("unavailable"));
      return;
    }

    const mine = ++generationRef.current;
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (mine !== generationRef.current) {
        stopStream(stream);
        return;
      }

      const handle = await beginPcmCapture(stream);
      if (mine !== generationRef.current) {
        handle.cancel();
        return;
      }

      captureRef.current = handle;
      startedAtRef.current = Date.now();
      setElapsed(0);
      setDictationState("recording");

      clearTimer();
      timerRef.current = window.setInterval(() => {
        const seconds = Math.floor((Date.now() - startedAtRef.current) / 1000);
        setElapsed(seconds);
        if (seconds >= MAX_RECORDING_SECONDS) {
          void stopRef.current();
        }
      }, 250);
    } catch (failure) {
      stopStream(stream);
      if (mine !== generationRef.current) return;
      setError(formatMicError(failure));
      setElapsed(0);
      setDictationState("idle");
    }
  }, [browserSupported, clearTimer, setDictationState, status]);

  const toggle = useCallback(async () => {
    if (stateRef.current === "recording") {
      await stop();
    } else if (stateRef.current === "idle") {
      await start();
    }
  }, [start, stop]);

  return {
    available,
    enabled,
    reason,
    state,
    elapsed,
    error,
    start,
    stop,
    cancel,
    toggle,
  };
}
