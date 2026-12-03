import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Camera,
  CheckCircle2,
  Cpu,
  Image as ImageIcon,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Sliders,
  Sparkles,
  Upload,
  Wifi,
  WifiOff,
  Zap,
} from 'lucide-react';
import { CompareSceneManager } from '../skeleton/CompareSceneManager';
import {
  CompareCameraPreset,
  CompareClipSummary,
  CompareFaultDeltas,
  CompareTelemetrySnapshot,
} from '../types/compare';

type RenderBackendMode = 'neural' | 'gs';
type BgMode = 'gym' | 'dark' | 'white';
type ResPreset = 'fast' | 'hd';

interface AvatarPresetInfo {
  id: string;
  numViews: number;
  cached: boolean;
  reconSec: number | null;
}

interface HealthInfo {
  status: string;
  modelName: string;
  supportsGs: boolean;
  gpu: string;
  vramAllocatedMb: number;
  activeAvatarId: string | null;
  presets: AvatarPresetInfo[];
}

interface LiveStats {
  fps: number;
  renderMs: number;
  serverMs: number;
  rttMs: number;
  width: number;
  height: number;
  reconSec: number | null;
}

const DEFAULT_FAULTS: CompareFaultDeltas = {
  kneeValgusDeg: 0,
  lumbarFlexDeg: 0,
  heelLiftDeg: 0,
  trunkLeanDeg: 0,
  hipShiftDeg: 0,
  elbowFlareDeg: 0,
  shoulderShrugDeg: 0,
  dynamicCoupling: true,
};

const FAULT_PRESETS: {
  id: string;
  label: string;
  tone: 'good' | 'warn';
  patch: Partial<Omit<CompareFaultDeltas, 'dynamicCoupling'>>;
}[] = [
  { id: 'standard', label: '标准动作', tone: 'good', patch: {} },
  { id: 'valgus', label: '动态膝盖内扣 22°', tone: 'warn', patch: { kneeValgusDeg: 22 } },
  { id: 'good_morning', label: '早安式前倾圆背', tone: 'warn', patch: { trunkLeanDeg: 22, lumbarFlexDeg: 18 } },
  { id: 'butt_wink', label: '蹲底圆背', tone: 'warn', patch: { lumbarFlexDeg: 24 } },
  { id: 'heel_lift', label: '脚跟代偿抬起', tone: 'warn', patch: { heelLiftDeg: 20, trunkLeanDeg: 8 } },
  { id: 'hip_shift', label: '重心偏移', tone: 'warn', patch: { hipShiftDeg: 12, kneeValgusDeg: 10 } },
];

const SLIDER_SPECS: {
  key: keyof Omit<CompareFaultDeltas, 'dynamicCoupling'>;
  label: string;
  min: number;
  max: number;
}[] = [
  { key: 'kneeValgusDeg', label: '膝盖内扣 / 外展', min: -25, max: 25 },
  { key: 'lumbarFlexDeg', label: '腰椎圆背 / 塌腰', min: -20, max: 35 },
  { key: 'heelLiftDeg', label: '脚跟代偿抬起', min: 0, max: 30 },
  { key: 'trunkLeanDeg', label: '躯干额外前倾', min: -15, max: 25 },
  { key: 'hipShiftDeg', label: '重心左右偏移', min: -15, max: 15 },
  { key: 'elbowFlareDeg', label: '手肘外撇代偿', min: -20, max: 35 },
  { key: 'shoulderShrugDeg', label: '耸肩代偿', min: 0, max: 25 },
];

const AVATAR_LABELS: Record<string, { title: string; sub: string; thumb?: string }> = {
  white_mv: {
    title: '白人运动员 · 多视角 (6图)',
    sub: '正面+侧面融合 · 360° 更稳',
    thumb: '/h3-realphoto-experiment/ref_photos/ref_white_fullbody.png',
  },
  white_1v: {
    title: '白人运动员 · 单图 (1图)',
    sub: '仅 1 张手机全身照 0.8s 建人',
    thumb: '/h3-realphoto-experiment/ref_photos/ref_white_fullbody.png',
  },
  black_mv: {
    title: '黑人运动员 · 多视角 (6图)',
    sub: '正面+侧面融合 · 360° 更稳',
    thumb: '/h3-realphoto-experiment/ref_photos/ref_black_fullbody.png',
  },
  black_1v: {
    title: '黑人运动员 · 单图 (1图)',
    sub: '仅 1 张手机全身照 0.8s 建人',
    thumb: '/h3-realphoto-experiment/ref_photos/ref_black_fullbody.png',
  },
};

function buildWsUrl(): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/lhm`;
}

export const RealtimeAvatarStudio: React.FC = () => {
  const skelContainerRef = useRef<HTMLDivElement>(null);
  const skelHudRef = useRef<HTMLCanvasElement>(null);
  const avatarCanvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const sceneRef = useRef<CompareSceneManager | null>(null);

  const [skelReady, setSkelReady] = useState(false);
  const [clips, setClips] = useState<CompareClipSummary[]>([]);
  const [activeClipId, setActiveClipId] = useState('opensim_squat');
  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1.0);
  const [progress, setProgress] = useState(0);
  const [faults, setFaults] = useState<CompareFaultDeltas>(DEFAULT_FAULTS);
  const [telemetry, setTelemetry] = useState<CompareTelemetrySnapshot | null>(null);

  // Server & Avatar state
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const [activeAvatarId, setActiveAvatarId] = useState<string>('white_mv');
  const [switchingAvatar, setSwitchingAvatar] = useState(false);
  const [rendererMode, setRendererMode] = useState<RenderBackendMode>('neural');
  const [bgMode, setBgMode] = useState<BgMode>('gym');
  const [resPreset, setResPreset] = useState<ResPreset>('hd');
  const [syncOrbit, setSyncOrbit] = useState(true);
  const [manualAzimuth, setManualAzimuth] = useState(0);
  const [liveStats, setLiveStats] = useState<LiveStats>({
    fps: 0,
    renderMs: 0,
    serverMs: 0,
    rttMs: 0,
    width: 420,
    height: 700,
    reconSec: null,
  });

  const isPlayingRef = useRef(isPlaying);
  const speedRef = useRef(speed);
  const progressRef = useRef(progress);
  const activeClipRef = useRef<CompareClipSummary | undefined>(undefined);
  const avatarIdRef = useRef(activeAvatarId);
  const rendererModeRef = useRef(rendererMode);
  const bgModeRef = useRef(bgMode);
  const resPresetRef = useRef(resPreset);
  const syncOrbitRef = useRef(syncOrbit);
  const manualAzimuthRef = useRef(manualAzimuth);

  const wsRef = useRef<WebSocket | null>(null);
  const inFlightCountRef = useRef(0);
  const lastDrawnSeqRef = useRef(0);
  const lastPumpAtRef = useRef(0);
  const seqRef = useRef(0);
  const sendTimestampsRef = useRef<Map<number, number>>(new Map());
  const frameTimesRef = useRef<number[]>([]);

  isPlayingRef.current = isPlaying;
  speedRef.current = speed;
  avatarIdRef.current = activeAvatarId;
  rendererModeRef.current = rendererMode;
  bgModeRef.current = bgMode;
  resPresetRef.current = resPreset;
  syncOrbitRef.current = syncOrbit;
  manualAzimuthRef.current = manualAzimuth;

  const activeClip = useMemo(
    () => clips.find((c) => c.id === activeClipId) ?? clips[0],
    [clips, activeClipId]
  );
  activeClipRef.current = activeClip;

  // 1. Initialize Three.js skeleton driver (MHR-only translucent + 127 joints)
  useEffect(() => {
    const container = skelContainerRef.current;
    const hud = skelHudRef.current;
    if (!container || !hud) return;

    const mgr = new CompareSceneManager(container, hud, {
      onReady: (loadedClips) => {
        setClips(loadedClips);
        mgr.setLayout('mhr-only', true);
        mgr.setMhrVisualMode('hybrid');
        mgr.setCameraPreset('front', true);
        mgr.setShowHudLabels(false);
        setSkelReady(true);
        const snap = mgr.setFrame(0);
        if (snap) setTelemetry(snap);
      },
      onError: (msg) => setServerError(msg),
    });
    sceneRef.current = mgr;

    return () => {
      mgr.dispose();
      sceneRef.current = null;
    };
  }, []);

  // 2. Fetch server health & preset avatars
  const fetchHealth = useCallback(async () => {
    try {
      const resp = await fetch('/api/lhm/health');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = (await resp.json()) as HealthInfo;
      setHealth(data);
      setServerError(null);
      if (data.activeAvatarId) {
        setActiveAvatarId(data.activeAvatarId);
      } else if (data.presets.length > 0) {
        const preferred =
          data.presets.find((p) => p.id === 'white_mv')?.id ?? data.presets[0].id;
        setActiveAvatarId(preferred);
      }
      return data;
    } catch {
      setHealth(null);
      setServerError('未检测到 LHM++ 实时推理服务（端口 30021），请确认远端 GPU 推理服务与 SSH 隧道已开启。');
      return null;
    }
  }, []);

  useEffect(() => {
    void fetchHealth();
  }, [fetchHealth]);

  // 3. WebSocket live binary frame receiver with auto-reconnect
  useEffect(() => {
    let closed = false;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (closed) return;
      const ws = new WebSocket(buildWsUrl());
      ws.binaryType = 'arraybuffer';
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
        setServerError(null);
        inFlightCountRef.current = 0;
        lastDrawnSeqRef.current = 0;
      };

      ws.onmessage = async (ev) => {
        inFlightCountRef.current = Math.max(0, inFlightCountRef.current - 1);
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.error) setServerError(String(msg.error));
          } catch {
            // ignore
          }
          return;
        }
        const buf = ev.data as ArrayBuffer;
        if (buf.byteLength < 8) return;
        const view = new DataView(buf);
        const headerLen = view.getUint32(0, false);
        if (4 + headerLen >= buf.byteLength) return;

        const headerBytes = new Uint8Array(buf, 4, headerLen);
        const header = JSON.parse(new TextDecoder().decode(headerBytes)) as {
          seq: number;
          renderMs: number;
          serverMs: number;
          width: number;
          height: number;
        };
        if (header.seq < lastDrawnSeqRef.current) return;
        lastDrawnSeqRef.current = header.seq;
        const jpegBlob = new Blob([buf.slice(4 + headerLen)], { type: 'image/jpeg' });
        const now = performance.now();
        const sentAt = sendTimestampsRef.current.get(header.seq);
        if (sentAt !== undefined) {
          sendTimestampsRef.current.delete(header.seq);
        }
        const rttMs = sentAt !== undefined ? now - sentAt : header.serverMs;

        frameTimesRef.current.push(now);
        while (frameTimesRef.current.length > 0 && now - frameTimesRef.current[0] > 1500) {
          frameTimesRef.current.shift();
        }
        const spanSec =
          frameTimesRef.current.length >= 2
            ? (frameTimesRef.current[frameTimesRef.current.length - 1] - frameTimesRef.current[0]) / 1000
            : 0;
        const fps = spanSec > 0.05 ? (frameTimesRef.current.length - 1) / spanSec : 0;

        setLiveStats((prev) => ({
          ...prev,
          fps: Number(fps.toFixed(1)),
          renderMs: header.renderMs,
          serverMs: header.serverMs,
          rttMs: Number(rttMs.toFixed(1)),
          width: header.width,
          height: header.height,
        }));

        try {
          const bmp = await createImageBitmap(jpegBlob);
          const canvas = avatarCanvasRef.current;
          if (canvas) {
            if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
              canvas.width = bmp.width;
              canvas.height = bmp.height;
            }
            const ctx = canvas.getContext('2d');
            if (ctx) {
              ctx.drawImage(bmp, 0, 0);
            }
          }
          bmp.close();
        } catch {
          // ignore decode race on unmount
        }
      };

      ws.onerror = () => {
        inFlightCountRef.current = 0;
      };

      ws.onclose = () => {
        setWsConnected(false);
        inFlightCountRef.current = 0;
        if (!closed) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };
    };

    connect();

    return () => {
      closed = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, []);

  // 4. Unified 60fps skeleton playback + shallow-pipeline WebSocket pose pump
  const pumpPoseToServer = useCallback(() => {
    const ws = wsRef.current;
    const mgr = sceneRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !mgr || !mgr.isReady()) return;

    const maxInFlight = rendererModeRef.current === 'gs' ? 4 : 3;
    const minIntervalMs = rendererModeRef.current === 'gs' ? 20 : 38;
    const now = performance.now();
    if (inFlightCountRef.current >= maxInFlight) return;
    if (now - lastPumpAtRef.current < minIntervalMs) return;

    const pkt = mgr.getSmplxPosePacket();
    if (!pkt) return;

    const orbit = mgr.getCameraOrbitState();
    const azimuthDeg = syncOrbitRef.current ? orbit.azimuthDeg : manualAzimuthRef.current;
    const elevationDeg = syncOrbitRef.current ? Math.max(-25, Math.min(35, orbit.elevationDeg)) : 4.0;
    const distance = syncOrbitRef.current ? Math.max(2.2, Math.min(5.0, orbit.distance * 1.1)) : 3.15;

    const [width, height] = resPresetRef.current === 'fast' ? [336, 560] : [420, 700];
    const seq = ++seqRef.current;
    lastPumpAtRef.current = now;
    sendTimestampsRef.current.set(seq, now);
    if (sendTimestampsRef.current.size > 32) {
      const oldest = sendTimestampsRef.current.keys().next().value;
      if (oldest !== undefined) sendTimestampsRef.current.delete(oldest);
    }

    inFlightCountRef.current += 1;
    ws.send(
      JSON.stringify({
        seq,
        avatarId: avatarIdRef.current,
        rootPose: pkt.rootPose,
        bodyPose: pkt.bodyPose,
        trans: pkt.trans,
        azimuthDeg,
        elevationDeg,
        distance,
        width,
        height,
        renderer: rendererModeRef.current,
        bgMode: bgModeRef.current,
        jpegQuality: 82,
      })
    );
  }, []);

  useEffect(() => {
    if (!skelReady) return;
    let raf = 0;
    let last = performance.now();

    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      const dt = Math.min(0.08, (now - last) / 1000);
      last = now;

      if (isPlayingRef.current) {
        const dur = Math.max(0.5, activeClipRef.current?.duration ?? 1.3);
        let next = progressRef.current + (dt * speedRef.current) / dur;
        if (next >= 1) next -= Math.floor(next);
        progressRef.current = next;
        setProgress(next);
        const snap = sceneRef.current?.setFrame(next);
        if (snap) setTelemetry(snap);
      }

      pumpPoseToServer();
    };

    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [skelReady, pumpPoseToServer]);

  const handleSelectAvatar = async (avatarId: string) => {
    setSwitchingAvatar(true);
    setServerError(null);
    try {
      const resp = await fetch('/api/lhm/api/avatar/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ avatarId }),
      });
      if (!resp.ok) throw new Error(await resp.text());
      const data = (await resp.json()) as { avatarId: string; reconSec: number };
      setActiveAvatarId(data.avatarId);
      setLiveStats((prev) => ({ ...prev, reconSec: data.reconSec }));
      void fetchHealth();
    } catch (e) {
      setServerError(`切换真人模型失败: ${String(e)}`);
    } finally {
      setSwitchingAvatar(false);
    }
  };

  const handleUploadPhotos = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setSwitchingAvatar(true);
    setServerError(null);
    try {
      const fd = new FormData();
      const customId = `custom_${Date.now().toString().slice(-4)}`;
      fd.append('avatarId', customId);
      Array.from(files)
        .slice(0, 8)
        .forEach((f) => fd.append('files', f));
      const resp = await fetch('/api/lhm/api/avatar/upload', { method: 'POST', body: fd });
      if (!resp.ok) throw new Error(await resp.text());
      const data = (await resp.json()) as { avatarId: string; reconSec: number };
      setActiveAvatarId(data.avatarId);
      setLiveStats((prev) => ({ ...prev, reconSec: data.reconSec }));
      void fetchHealth();
    } catch (e) {
      setServerError(`上传重建失败: ${String(e)}`);
    } finally {
      setSwitchingAvatar(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleSelectClip = (clipId: string) => {
    setActiveClipId(clipId);
    progressRef.current = 0;
    setProgress(0);
    sceneRef.current?.setClip(clipId);
    const snap = sceneRef.current?.setFrame(0);
    if (snap) setTelemetry(snap);
  };

  const handleFaultChange = (key: keyof Omit<CompareFaultDeltas, 'dynamicCoupling'>, val: number) => {
    const next = { ...faults, [key]: val };
    setFaults(next);
    const snap = sceneRef.current?.setFaults(next);
    if (snap) setTelemetry(snap);
  };

  const handleApplyPreset = (patch: Partial<Omit<CompareFaultDeltas, 'dynamicCoupling'>>) => {
    const next: CompareFaultDeltas = {
      ...DEFAULT_FAULTS,
      dynamicCoupling: faults.dynamicCoupling,
      ...patch,
    };
    setFaults(next);
    const snap = sceneRef.current?.setFaults(next);
    if (snap) setTelemetry(snap);
  };

  const handleCameraSnap = (preset: CompareCameraPreset, azimDeg: number) => {
    sceneRef.current?.setCameraPreset(preset, false);
    setManualAzimuth(azimDeg);
  };

  const presetList = useMemo(() => {
    const serverPresets = health?.presets ?? [];
    if (serverPresets.length > 0) return serverPresets;
    return [
      { id: 'white_mv', numViews: 6, cached: false, reconSec: null },
      { id: 'white_1v', numViews: 1, cached: false, reconSec: null },
      { id: 'black_mv', numViews: 6, cached: false, reconSec: null },
      { id: 'black_1v', numViews: 1, cached: false, reconSec: null },
    ];
  }, [health]);

  const effFaults = telemetry?.effectiveFaults ?? null;

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', background: '#090d14', overflow: 'hidden' }}>
      {/* Left Sidebar: Avatar Library + Render Settings + Exercise Picker */}
      <aside
        style={{
          width: 256,
          flexShrink: 0,
          background: 'rgba(13, 19, 31, 0.96)',
          borderRight: '1px solid var(--border-subtle)',
          display: 'flex',
          flexDirection: 'column',
          overflowY: 'auto',
          padding: 10,
          gap: 12,
        }}
      >
        {/* Connection Status Card */}
        <div
          style={{
            padding: '8px 10px',
            borderRadius: 9,
            background: wsConnected ? 'rgba(16, 185, 129, 0.12)' : 'rgba(239, 68, 68, 0.12)',
            border: wsConnected
              ? '1px solid rgba(52, 211, 153, 0.42)'
              : '1px solid rgba(248, 113, 113, 0.45)',
            display: 'flex',
            flexDirection: 'column',
            gap: 4,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 5,
                fontSize: 11.5,
                fontWeight: 700,
                color: wsConnected ? '#6ee7b7' : '#fca5a5',
              }}
            >
              {wsConnected ? <Wifi size={13} /> : <WifiOff size={13} />}
              {wsConnected ? 'LHM++ 实时引擎已连接' : '等待实时引擎连接'}
            </span>
            <button
              type="button"
              onClick={() => void fetchHealth()}
              title="刷新服务状态"
              style={{
                border: 'none',
                background: 'transparent',
                color: '#94a3b8',
                cursor: 'pointer',
                padding: 2,
              }}
            >
              <RefreshCw size={12} />
            </button>
          </div>
          <div style={{ fontSize: 10, color: '#94a3b8', lineHeight: 1.4 }}>
            {health
              ? `${health.modelName} · ${health.gpu} (${Math.round(health.vramAllocatedMb)} MB)`
              : '端口 30021 · Route 1 前馈 3DGS'}
          </div>
        </div>

        {/* Real-Person Avatar Selector */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: 11.5, fontWeight: 700, color: '#e2e8f0' }}>真人 3DGS 角色（秒级建人）</span>
            <button
              type="button"
              disabled={switchingAvatar}
              onClick={() => fileInputRef.current?.click()}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                fontSize: 10.5,
                fontWeight: 600,
                padding: '3px 7px',
                borderRadius: 6,
                border: '1px solid rgba(56, 189, 248, 0.45)',
                background: 'rgba(14, 165, 233, 0.16)',
                color: '#7dd3fc',
                cursor: 'pointer',
              }}
            >
              <Upload size={11} />
              上传照片
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              style={{ display: 'none' }}
              onChange={(e) => void handleUploadPhotos(e.target.files)}
            />
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
            {presetList.map((p) => {
              const meta = AVATAR_LABELS[p.id] ?? {
                title: `${p.id} (${p.numViews}图)`,
                sub: '自定义上传真人角色',
              };
              const active = activeAvatarId === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  disabled={switchingAvatar}
                  onClick={() => void handleSelectAvatar(p.id)}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                    padding: '6px 7px',
                    borderRadius: 8,
                    textAlign: 'left',
                    cursor: 'pointer',
                    border: active
                      ? '1px solid rgba(52, 211, 153, 0.65)'
                      : '1px solid var(--border-subtle)',
                    background: active ? 'rgba(16, 185, 129, 0.14)' : 'rgba(15, 23, 42, 0.68)',
                  }}
                >
                  {meta.thumb ? (
                    <img
                      src={meta.thumb}
                      alt={meta.title}
                      style={{
                        width: 30,
                        height: 40,
                        objectFit: 'cover',
                        borderRadius: 5,
                        flexShrink: 0,
                        border: '1px solid rgba(148,163,184,0.25)',
                      }}
                    />
                  ) : (
                    <div
                      style={{
                        width: 30,
                        height: 40,
                        borderRadius: 5,
                        background: 'rgba(56,189,248,0.18)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        color: '#7dd3fc',
                        flexShrink: 0,
                      }}
                    >
                      <ImageIcon size={14} />
                    </div>
                  )}
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div
                      style={{
                        fontSize: 11,
                        fontWeight: 600,
                        color: active ? '#a7f3d0' : '#f1f5f9',
                        whiteSpace: 'nowrap',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                      }}
                    >
                      {meta.title}
                    </div>
                    <div style={{ fontSize: 9.5, color: '#94a3b8' }}>
                      {p.reconSec !== null ? `已缓存 · 建人 ${p.reconSec}s` : meta.sub}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Render & Background Controls */}
        <div
          style={{
            padding: 8,
            borderRadius: 8,
            border: '1px solid var(--border-subtle)',
            background: 'rgba(15, 23, 42, 0.65)',
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}
        >
          <div style={{ fontSize: 11, fontWeight: 700, color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: 5 }}>
            <Cpu size={12} />
            <span>渲染管线与背景</span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
            <button
              type="button"
              onClick={() => setRendererMode('neural')}
              style={miniToggleStyle(rendererMode === 'neural', 'emerald')}
            >
              PixelShuffle 精修
            </button>
            <button
              type="button"
              disabled={health !== null && !health.supportsGs}
              onClick={() => setRendererMode('gs')}
              style={miniToggleStyle(rendererMode === 'gs', 'cyan')}
            >
              纯 3DGS 极速
            </button>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 4 }}>
            {(
              [
                ['gym', '真实健身房'],
                ['dark', '暗色棚拍'],
                ['white', '纯白背景'],
              ] as [BgMode, string][]
            ).map(([id, lbl]) => (
              <button
                key={id}
                type="button"
                onClick={() => setBgMode(id)}
                style={miniToggleStyle(bgMode === id, 'cyan')}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
            <button
              type="button"
              onClick={() => setResPreset('fast')}
              style={miniToggleStyle(resPreset === 'fast', 'amber')}
            >
              流畅 336×560
            </button>
            <button
              type="button"
              onClick={() => setResPreset('hd')}
              style={miniToggleStyle(resPreset === 'hd', 'amber')}
            >
              清晰 420×700
            </button>
          </div>
        </div>

        {/* Exercise Library */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 5, flex: 1, minHeight: 0 }}>
          <div style={{ fontSize: 11.5, fontWeight: 700, color: '#e2e8f0' }}>驱动动作库（实测动捕）</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4, overflowY: 'auto' }}>
            {clips.map((c) => {
              const active = c.id === activeClipId;
              return (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => handleSelectClip(c.id)}
                  style={{
                    padding: '6px 8px',
                    borderRadius: 7,
                    textAlign: 'left',
                    cursor: 'pointer',
                    border: active
                      ? '1px solid rgba(56, 189, 248, 0.58)'
                      : '1px solid rgba(148, 163, 184, 0.14)',
                    background: active ? 'rgba(14, 165, 233, 0.16)' : 'rgba(15, 23, 42, 0.5)',
                    color: active ? '#e0f2fe' : '#cbd5e1',
                    fontSize: 11,
                    fontWeight: active ? 600 : 400,
                  }}
                >
                  <div>{c.name}</div>
                  <div style={{ fontSize: 9.5, color: '#94a3b8' }}>
                    {c.category} · {c.duration.toFixed(1)}s
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </aside>

      {/* Center Split Viewport: Left 3D Skeleton <-> Right Real-Time Real-Person 3DGS */}
      <main style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', position: 'relative' }}>
        {/* Top Camera + Telemetry Bar */}
        <div
          style={{
            height: 44,
            padding: '0 12px',
            borderBottom: '1px solid var(--border-subtle)',
            background: 'rgba(11, 16, 26, 0.92)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            flexShrink: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Camera size={13} color="#7dd3fc" />
            {(
              [
                ['front', '正面 0°', 0],
                ['threeQuarter', '45° 透视', 35],
                ['side', '侧面 90°', 90],
                ['back', '背面 180°', 180],
              ] as [CompareCameraPreset, string, number][]
            ).map(([preset, lbl, az]) => (
              <button
                key={preset}
                type="button"
                onClick={() => handleCameraSnap(preset, az)}
                style={miniToggleStyle(false, 'cyan')}
              >
                {lbl}
              </button>
            ))}
            <button
              type="button"
              onClick={() => setSyncOrbit((s) => !s)}
              style={miniToggleStyle(syncOrbit, 'emerald')}
              title="拖动左侧 3D 骨架视角时，右侧真人 3DGS 同步 360° 旋转"
            >
              {syncOrbit ? '✓ 同步 360° 视角' : '锁定机位'}
            </button>
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              fontSize: 11,
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            <span style={statChipStyle('#6ee7b7')}>
              <Zap size={11} /> {liveStats.fps.toFixed(1)} FPS
            </span>
            <span style={statChipStyle('#7dd3fc')}>GPU {liveStats.renderMs.toFixed(1)} ms</span>
            <span style={statChipStyle('#fde68a')}>RTT {liveStats.rttMs.toFixed(0)} ms</span>
            <span style={statChipStyle('#cbd5e1')}>
              {liveStats.width}×{liveStats.height}
            </span>
          </div>
        </div>

        {/* Split Stage */}
        <div style={{ flex: 1, minHeight: 0, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 1, background: '#1e293b' }}>
          {/* Left: 3D Skeleton Driver */}
          <div style={{ position: 'relative', background: '#0b1018', overflow: 'hidden' }}>
            <div ref={skelContainerRef} style={{ width: '100%', height: '100%' }} />
            <canvas
              ref={skelHudRef}
              style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
            />
            <div
              style={{
                position: 'absolute',
                left: 10,
                top: 10,
                padding: '4px 9px',
                borderRadius: 7,
                background: 'rgba(11, 16, 26, 0.82)',
                border: '1px solid rgba(167, 139, 250, 0.45)',
                color: '#ddd6fe',
                fontSize: 11,
                fontWeight: 600,
              }}
            >
              驱动层 · Meta MHR 127 关节（左键拖动 360° 旋转）
            </div>
          </div>

          {/* Right: Live LHM++ Real-Person 3DGS Output */}
          <div
            style={{
              position: 'relative',
              background: bgMode === 'white' ? '#f8fafc' : '#0b1018',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              overflow: 'hidden',
            }}
          >
            <canvas
              ref={avatarCanvasRef}
              style={{
                maxWidth: '100%',
                maxHeight: '100%',
                width: 'auto',
                height: '100%',
                objectFit: 'contain',
                display: 'block',
              }}
            />

            <div
              style={{
                position: 'absolute',
                left: 10,
                top: 10,
                padding: '4px 9px',
                borderRadius: 7,
                background: 'rgba(11, 16, 26, 0.84)',
                border: '1px solid rgba(52, 211, 153, 0.5)',
                color: '#6ee7b7',
                fontSize: 11,
                fontWeight: 600,
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
              }}
            >
              <Sparkles size={12} />
              <span>
                实时真人 3DGS · {rendererMode === 'neural' ? 'PixelShuffle' : 'Pure GS'} · {activeAvatarId}
              </span>
            </div>

            {switchingAvatar && (
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  background: 'rgba(9, 13, 20, 0.76)',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: 8,
                  color: '#e2e8f0',
                  fontSize: 12.5,
                }}
              >
                <Loader2 size={24} className="spin" />
                <span>LHM++ 正在秒级重建 16 万高斯点真人模型 (~1s)...</span>
              </div>
            )}

            {serverError && !wsConnected && (
              <div
                style={{
                  position: 'absolute',
                  inset: 16,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  pointerEvents: 'none',
                }}
              >
                <div
                  style={{
                    maxWidth: 360,
                    padding: 14,
                    borderRadius: 10,
                    background: 'rgba(15, 23, 42, 0.94)',
                    border: '1px solid rgba(248, 113, 113, 0.5)',
                    color: '#fecaca',
                    fontSize: 12,
                    lineHeight: 1.55,
                  }}
                >
                  {serverError}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Bottom Playback Dock */}
        <div
          style={{
            height: 48,
            padding: '0 14px',
            borderTop: '1px solid var(--border-subtle)',
            background: 'rgba(11, 16, 26, 0.96)',
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            flexShrink: 0,
          }}
        >
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            style={{
              width: 30,
              height: 30,
              borderRadius: 7,
              border: '1px solid rgba(56, 189, 248, 0.45)',
              background: 'rgba(14, 165, 233, 0.2)',
              color: '#e0f2fe',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
            }}
          >
            {isPlaying ? <Pause size={14} /> : <Play size={14} />}
          </button>

          <input
            type="range"
            min={0}
            max={1}
            step={0.002}
            value={progress}
            onChange={(e) => {
              const v = parseFloat(e.target.value);
              progressRef.current = v;
              setProgress(v);
              const snap = sceneRef.current?.setFrame(v);
              if (snap) setTelemetry(snap);
            }}
            style={{ flex: 1, accentColor: '#38bdf8' }}
          />

          <span style={{ fontSize: 11, color: '#94a3b8', fontVariantNumeric: 'tabular-nums', width: 42 }}>
            {Math.round(progress * 100)}%
          </span>

          {[0.5, 1.0].map((sp) => (
            <button
              key={sp}
              type="button"
              onClick={() => setSpeed(sp)}
              style={miniToggleStyle(Math.abs(speed - sp) < 0.05, 'cyan')}
            >
              {sp}×
            </button>
          ))}
        </div>
      </main>

      {/* Right Sidebar: Real-Time Biomechanical Fault Sliders */}
      <aside
        style={{
          width: 300,
          flexShrink: 0,
          background: 'rgba(13, 19, 31, 0.96)',
          borderLeft: '1px solid var(--border-subtle)',
          display: 'flex',
          flexDirection: 'column',
          overflowY: 'auto',
          padding: 10,
          gap: 10,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc', display: 'flex', alignItems: 'center', gap: 5 }}>
            <Sliders size={13} color="#fbbf24" />
            <span>实时真人动作错姿调控</span>
          </span>
          <button
            type="button"
            onClick={() => handleApplyPreset({})}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              padding: '3px 7px',
              borderRadius: 6,
              border: '1px solid rgba(52, 211, 153, 0.4)',
              background: 'rgba(16, 185, 129, 0.14)',
              color: '#6ee7b7',
              fontSize: 10.5,
              cursor: 'pointer',
            }}
          >
            <RotateCcw size={10} />
            归零
          </button>
        </div>

        {/* One-Click Presets */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
          {FAULT_PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => handleApplyPreset(p.patch)}
              style={{
                padding: '5px 8px',
                borderRadius: 6,
                fontSize: 11,
                cursor: 'pointer',
                border:
                  p.tone === 'good'
                    ? '1px solid rgba(52, 211, 153, 0.4)'
                    : '1px solid rgba(251, 191, 36, 0.42)',
                background:
                  p.tone === 'good' ? 'rgba(16, 185, 129, 0.12)' : 'rgba(245, 158, 11, 0.12)',
                color: p.tone === 'good' ? '#a7f3d0' : '#fde68a',
                fontWeight: 500,
              }}
            >
              {p.label}
            </button>
          ))}
        </div>

        {/* Dynamic Coupling Toggle */}
        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: '6px 9px',
            borderRadius: 7,
            background: 'rgba(15, 23, 42, 0.7)',
            border: '1px solid var(--border-subtle)',
            fontSize: 11,
            color: '#cbd5e1',
            cursor: 'pointer',
          }}
        >
          <span>随下蹲深度动态耦合（越蹲越明显）</span>
          <input
            type="checkbox"
            checked={faults.dynamicCoupling}
            onChange={(e) => {
              const next = { ...faults, dynamicCoupling: e.target.checked };
              setFaults(next);
              const snap = sceneRef.current?.setFaults(next);
              if (snap) setTelemetry(snap);
            }}
            style={{ accentColor: '#38bdf8' }}
          />
        </label>

        {/* 7 Sliders */}
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
            padding: 9,
            borderRadius: 9,
            background: 'rgba(15, 23, 42, 0.7)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          {SLIDER_SPECS.map((item) => {
            const val = faults[item.key];
            const effVal = effFaults ? effFaults[item.key] : val;
            return (
              <div key={item.key}>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    fontSize: 11,
                    marginBottom: 2,
                  }}
                >
                  <span style={{ color: '#e2e8f0' }}>{item.label}</span>
                  <span style={{ fontVariantNumeric: 'tabular-nums', display: 'flex', gap: 6 }}>
                    {faults.dynamicCoupling && val !== 0 && (
                      <span style={{ color: '#7dd3fc', fontSize: 10 }}>
                        实时 {effVal > 0 ? `+${effVal.toFixed(1)}` : effVal.toFixed(1)}°
                      </span>
                    )}
                    <span style={{ color: val !== 0 ? '#fbbf24' : '#94a3b8', fontWeight: 700 }}>
                      {val > 0 ? `+${val}` : val}°
                    </span>
                  </span>
                </div>
                <input
                  type="range"
                  min={item.min}
                  max={item.max}
                  step={1}
                  value={val}
                  onChange={(e) => handleFaultChange(item.key, parseFloat(e.target.value))}
                  style={{ width: '100%', accentColor: '#f59e0b', cursor: 'pointer' }}
                />
              </div>
            );
          })}
        </div>

        {/* Live Telemetry Summary */}
        <div
          style={{
            padding: 9,
            borderRadius: 9,
            background: 'rgba(15, 23, 42, 0.65)',
            border: '1px solid var(--border-subtle)',
            fontSize: 10.5,
            color: '#94a3b8',
            lineHeight: 1.55,
          }}
        >
          <div style={{ color: '#cbd5e1', fontWeight: 600, marginBottom: 4, display: 'flex', alignItems: 'center', gap: 5 }}>
            <Activity size={12} color="#38bdf8" />
            <span>路线 1 · 前馈 3DGS 实时原理</span>
          </div>
          <div>• 一次建人：输入 1~8 张真人图 → LHM++ ~1s 生成 16 万 3D 高斯球并缓存显存</div>
          <div>• 零延迟调控：拖滑块 → 闭链腿部 IK → MHR 实时转 SMPL-X 轴角 → 单帧光栅化推流</div>
          <div style={{ marginTop: 4, color: '#6ee7b7', display: 'flex', alignItems: 'center', gap: 4 }}>
            <CheckCircle2 size={11} />
            <span>可与 H3 离线视频（~280s/条）同屏对比效率与真实度</span>
          </div>
        </div>
      </aside>
    </div>
  );
};

function miniToggleStyle(active: boolean, tone: 'cyan' | 'emerald' | 'amber'): React.CSSProperties {
  const palette =
    tone === 'emerald'
      ? { bg: 'rgba(16, 185, 129, 0.22)', border: 'rgba(52, 211, 153, 0.52)', text: '#6ee7b7' }
      : tone === 'amber'
        ? { bg: 'rgba(245, 158, 11, 0.22)', border: 'rgba(251, 191, 36, 0.5)', text: '#fde68a' }
        : { bg: 'rgba(56, 189, 248, 0.2)', border: 'rgba(56, 189, 248, 0.52)', text: '#7dd3fc' };
  return {
    border: active ? `1px solid ${palette.border}` : '1px solid rgba(148, 163, 184, 0.2)',
    background: active ? palette.bg : 'rgba(24, 33, 50, 0.72)',
    color: active ? palette.text : '#94a3b8',
    padding: '4px 7px',
    borderRadius: 6,
    fontSize: 10.5,
    fontWeight: active ? 600 : 500,
    cursor: 'pointer',
    whiteSpace: 'nowrap',
  };
}

function statChipStyle(color: string): React.CSSProperties {
  return {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    padding: '2px 7px',
    borderRadius: 999,
    background: 'rgba(15, 23, 42, 0.85)',
    border: '1px solid rgba(148, 163, 184, 0.22)',
    color,
    fontWeight: 600,
  };
}
