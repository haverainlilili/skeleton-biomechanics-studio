import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Eye,
  Footprints,
  Layers,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Search,
  Sliders,
  Square,
  Video,
  X,
} from 'lucide-react';
import { CompareSceneManager } from '../skeleton/CompareSceneManager';
import {
  AutomationCameraPreset,
  AutomationMhrStyle,
  AutomationViewMode,
  CompareCameraPreset,
  CompareClipSummary,
  CompareFaultDeltas,
  CompareLayoutMode,
  CompareTelemetrySnapshot,
  EffectiveFaultAngles,
  ExerciseCategory,
  MhrVisualMode,
  OsteofitCompareAutomationApi,
} from '../types/compare';
import { VideoRecordOptions, ViewportVideoRecorder } from '../utils/videoRecorder';
import { VideoExportModal } from './VideoExportModal';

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

type CategoryFilter = '全部' | ExerciseCategory;
const CATEGORY_FILTERS: CategoryFilter[] = ['全部', '下肢', '上肢', '核心与全身'];

interface FaultPresetOption {
  id: string;
  label: string;
  patch: Partial<Omit<CompareFaultDeltas, 'dynamicCoupling'>>;
}

function getFaultPresetsForClip(clip: CompareClipSummary | undefined): FaultPresetOption[] {
  const exType = clip?.exerciseType ?? 'squat';
  const cat = clip?.category ?? '下肢';

  if (exType === 'pushup' || exType === 'plank') {
    return [
      { id: 'clean', label: '标准动作', patch: {} },
      { id: 'hip_sag', label: '塌腰核心失稳', patch: { lumbarFlexDeg: -16 } },
      { id: 'elbow_flare', label: '手肘外撇 (>75°)', patch: { elbowFlareDeg: 28 } },
      { id: 'shrug', label: '耸肩代偿', patch: { shoulderShrugDeg: 16 } },
      { id: 'trunk_skew', label: '躯干歪斜', patch: { hipShiftDeg: 10 } },
    ];
  }

  if (cat === '上肢' || exType === 'overhead' || exType === 'raise') {
    return [
      { id: 'clean', label: '标准动作', patch: {} },
      { id: 'shrug', label: '耸肩代偿', patch: { shoulderShrugDeg: 18 } },
      { id: 'arch_back', label: '借力顶腰后仰', patch: { lumbarFlexDeg: -14, trunkLeanDeg: -10 } },
      { id: 'elbow_flare', label: '手肘外撇', patch: { elbowFlareDeg: 24 } },
      { id: 'trunk_skew', label: '躯干歪斜', patch: { hipShiftDeg: 10 } },
    ];
  }

  if (cat === '核心与全身') {
    return [
      { id: 'clean', label: '标准动作', patch: {} },
      { id: 'valgus', label: '动态膝盖内扣', patch: { kneeValgusDeg: 16 } },
      { id: 'trunk_skew', label: '躯干歪斜', patch: { hipShiftDeg: 10 } },
      { id: 'shrug', label: '耸肩代偿', patch: { shoulderShrugDeg: 15 } },
      { id: 'hunch', label: '含胸圆背', patch: { lumbarFlexDeg: 16 } },
    ];
  }

  return [
    { id: 'clean', label: '标准实测', patch: {} },
    { id: 'valgus', label: '动态膝盖内扣', patch: { kneeValgusDeg: 18 } },
    { id: 'butt_wink', label: '蹲底圆背 (Butt-Wink)', patch: { lumbarFlexDeg: 22 } },
    { id: 'heel_lift', label: '踝受限脚跟抬起', patch: { heelLiftDeg: 18, trunkLeanDeg: 8 } },
    { id: 'hip_shift', label: '重心左右偏移', patch: { hipShiftDeg: 10, kneeValgusDeg: 8 } },
    { id: 'good_morning', label: '早安式过度前倾', patch: { trunkLeanDeg: 20, lumbarFlexDeg: 10 } },
  ];
}

interface RiskTag {
  id: string;
  label: string;
  level: 'danger' | 'warn';
}

function getBiomechanicalRisks(eff: EffectiveFaultAngles | null): RiskTag[] {
  if (!eff) return [];
  const tags: RiskTag[] = [];

  if (Math.abs(eff.kneeValgusDeg) >= 13) {
    tags.push({ id: 'valgus', label: `ACL/髌股高风险 (${eff.kneeValgusDeg > 0 ? '内扣' : '外翻'} ${Math.abs(eff.kneeValgusDeg).toFixed(0)}°)`, level: 'danger' });
  } else if (Math.abs(eff.kneeValgusDeg) >= 10) {
    tags.push({ id: 'valgus', label: `膝力线警戒 (${Math.abs(eff.kneeValgusDeg).toFixed(0)}°)`, level: 'warn' });
  }

  if (eff.lumbarFlexDeg >= 15) {
    tags.push({ id: 'lumbar', label: `腰椎间盘剪切高风险 (+${eff.lumbarFlexDeg.toFixed(0)}°)`, level: 'danger' });
  } else if (eff.lumbarFlexDeg >= 10) {
    tags.push({ id: 'lumbar', label: `腰椎圆背警戒 (+${eff.lumbarFlexDeg.toFixed(0)}°)`, level: 'warn' });
  } else if (eff.lumbarFlexDeg <= -12) {
    tags.push({ id: 'lumbar', label: `塌腰小关节压迫高风险 (${eff.lumbarFlexDeg.toFixed(0)}°)`, level: 'danger' });
  } else if (eff.lumbarFlexDeg <= -8) {
    tags.push({ id: 'lumbar', label: `核心失稳塌腰警戒 (${eff.lumbarFlexDeg.toFixed(0)}°)`, level: 'warn' });
  }

  if (eff.heelLiftDeg >= 15) {
    tags.push({ id: 'heel', label: `踝背屈严重受限 (跟抬 ${eff.heelLiftDeg.toFixed(0)}°)`, level: 'warn' });
  } else if (eff.heelLiftDeg >= 8) {
    tags.push({ id: 'heel', label: `足跟代偿离地 (${eff.heelLiftDeg.toFixed(0)}°)`, level: 'warn' });
  }

  if (eff.trunkLeanDeg > 15) {
    tags.push({ id: 'trunk', label: `下背力矩过载 (前倾 +${eff.trunkLeanDeg.toFixed(0)}°)`, level: 'warn' });
  }

  if (Math.abs(eff.hipShiftDeg) >= 7) {
    tags.push({ id: 'hip', label: `单侧代偿过载 (偏移 ${Math.abs(eff.hipShiftDeg).toFixed(0)}°)`, level: 'warn' });
  }

  if (eff.elbowFlareDeg >= 20) {
    tags.push({ id: 'elbow', label: `肩峰撞击风险 (肘外撇 +${eff.elbowFlareDeg.toFixed(0)}°)`, level: 'warn' });
  }

  if (eff.shoulderShrugDeg >= 12) {
    tags.push({ id: 'shrug', label: `上斜方肌耸肩代偿 (+${eff.shoulderShrugDeg.toFixed(0)}°)`, level: 'warn' });
  }

  return tags;
}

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

const LAYOUT_OPTIONS: { id: CompareLayoutMode; label: string }[] = [
  { id: 'side-by-side', label: '并排对比' },
  { id: 'overlay', label: '重叠校准' },
  { id: 'opensim-only', label: '仅方案1' },
  { id: 'mhr-only', label: '仅方案3' },
];

const CAMERA_OPTIONS: { id: CompareCameraPreset; label: string }[] = [
  { id: 'threeQuarter', label: '45°透视' },
  { id: 'front', label: '正面' },
  { id: 'side', label: '侧面' },
  { id: 'back', label: '背面' },
  { id: 'feet', label: '足部特写' },
];

const MHR_VISUAL_OPTIONS: { id: MhrVisualMode; label: string }[] = [
  { id: 'hybrid', label: '半透明体表+127骨架' },
  { id: 'skeleton', label: '仅127关节骨架' },
  { id: 'skin', label: '实心体表蒙皮' },
];

export const EngineCompareStudio: React.FC = () => {
  const viewportRef = useRef<HTMLDivElement>(null);
  const hudCanvasRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<CompareSceneManager | null>(null);
  const recorderRef = useRef<ViewportVideoRecorder>(new ViewportVideoRecorder());

  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [clips, setClips] = useState<CompareClipSummary[]>([]);
  const [activeClipId, setActiveClipId] = useState('opensim_squat');
  const [categoryFilter, setCategoryFilter] = useState<CategoryFilter>('全部');
  const [searchQuery, setSearchQuery] = useState('');
  const [layout, setLayout] = useState<CompareLayoutMode>('side-by-side');
  const [mhrVisual, setMhrVisual] = useState<MhrVisualMode>('hybrid');
  const [showFootMarkers, setShowFootMarkers] = useState(true);
  const [showHudLabels, setShowHudLabels] = useState(true);

  const [isPlaying, setIsPlaying] = useState(true);
  const [progress, setProgress] = useState(0);
  const [speed, setSpeed] = useState(1.0);
  const [faultTab, setFaultTab] = useState<'real' | 'manual'>('real');
  const [selectedFaultClipId, setSelectedFaultClipId] = useState<string | null>(null);
  const [faultBlend, setFaultBlend] = useState(1.0);
  const [faults, setFaults] = useState<CompareFaultDeltas>(DEFAULT_FAULTS);
  const [telemetry, setTelemetry] = useState<CompareTelemetrySnapshot | null>(null);

  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSec, setRecordingSec] = useState(0);
  const [toast, setToast] = useState<string | null>(null);

  const isPlayingRef = useRef(isPlaying);
  const progressRef = useRef(progress);
  const speedRef = useRef(speed);
  const faultsRef = useRef(faults);
  const activeClipRef = useRef<CompareClipSummary | undefined>(undefined);
  const cycleTargetRef = useRef<{ active: boolean; accumulated: number; target: number }>({
    active: false,
    accumulated: 0,
    target: 1,
  });

  isPlayingRef.current = isPlaying;
  speedRef.current = speed;
  faultsRef.current = faults;
  activeClipRef.current = clips.find((c) => c.id === activeClipId) ?? clips[0];

  const categoryCounts = useMemo(() => {
    const counts: Record<CategoryFilter, number> = { 全部: clips.length, 下肢: 0, 上肢: 0, 核心与全身: 0 };
    for (const c of clips) {
      counts[c.category] = (counts[c.category] ?? 0) + 1;
    }
    return counts;
  }, [clips]);

  const filteredClips = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return clips.filter((c) => {
      if (categoryFilter !== '全部' && c.category !== categoryFilter) return false;
      if (!q) return true;
      const hay = `${c.name} ${c.enName} ${c.sourceLabel} ${c.category} ${c.exerciseType}`.toLowerCase();
      return hay.includes(q);
    });
  }, [clips, categoryFilter, searchQuery]);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(t);
  }, [toast]);

  useEffect(() => {
    const container = viewportRef.current;
    const hud = hudCanvasRef.current;
    if (!container || !hud) return;

    const mgr = new CompareSceneManager(container, hud, {
      onReady: (loadedClips) => {
        setClips(loadedClips);
        if (loadedClips[0]) {
          setActiveClipId(loadedClips[0].id);
        }
        setReady(true);
        const snap = mgr.setFrame(0);
        if (snap) setTelemetry(snap);
      },
      onError: (msg) => setError(msg),
    });
    sceneRef.current = mgr;

    const api: OsteofitCompareAutomationApi = {
      isReady: () => mgr.isReady(),
      setClip: (clipId: string) => {
        setActiveClipId(clipId);
        setSelectedFaultClipId(null);
        setFaultBlend(1.0);
        const cleanFaults: CompareFaultDeltas = {
          ...DEFAULT_FAULTS,
          dynamicCoupling: faultsRef.current.dynamicCoupling,
        };
        setFaults(cleanFaults);
        mgr.setFaults(cleanFaults);
        mgr.setClip(clipId);
        const snap = mgr.setFrame(progressRef.current);
        if (snap) setTelemetry(snap);
        mgr.renderNow();
      },
      setViewMode: (mode: AutomationViewMode) => {
        const modeMap: Record<AutomationViewMode, CompareLayoutMode> = {
          'side-by-side': 'side-by-side',
          overlay: 'overlay',
          opensim: 'opensim-only',
          mhr: 'mhr-only',
        };
        const mapped = modeMap[mode] ?? 'side-by-side';
        setLayout(mapped);
        mgr.setLayout(mapped, true);
        mgr.renderNow();
      },
      setCameraPreset: (preset: AutomationCameraPreset) => {
        const presetMap: Record<AutomationCameraPreset, CompareCameraPreset> = {
          iso: 'threeQuarter',
          front: 'front',
          side: 'side',
          back: 'back',
          feet: 'feet',
        };
        mgr.setCameraPreset(presetMap[preset] ?? 'threeQuarter', true);
        mgr.renderNow();
      },
      setMhrStyle: (style: AutomationMhrStyle) => {
        const styleMap: Record<AutomationMhrStyle, MhrVisualMode> = {
          translucent: 'hybrid',
          skeleton: 'skeleton',
          solid: 'skin',
        };
        const mapped = styleMap[style] ?? 'hybrid';
        setMhrVisual(mapped);
        mgr.setMhrVisualMode(mapped);
        mgr.renderNow();
      },
      setOverlays: (opts: { showLabels?: boolean; showGroundRing?: boolean }) => {
        if (opts.showLabels !== undefined) {
          setShowHudLabels(opts.showLabels);
          mgr.setShowHudLabels(opts.showLabels);
        }
        if (opts.showGroundRing !== undefined) {
          setShowFootMarkers(opts.showGroundRing);
          mgr.setShowFootMarkers(opts.showGroundRing);
          mgr.setShowGroundRings(opts.showGroundRing);
        }
        mgr.renderNow();
      },
      setRealFault: (opts: { variantClipId: string | null; blend: number }) => {
        const cleanFaults: CompareFaultDeltas = {
          ...DEFAULT_FAULTS,
          dynamicCoupling: faultsRef.current.dynamicCoupling,
        };
        setFaults(cleanFaults);
        mgr.setFaults(cleanFaults);
        setFaultTab('real');
        setSelectedFaultClipId(opts.variantClipId);
        setFaultBlend(opts.blend);
        const snap = mgr.setRealFaultVariant(opts.variantClipId, opts.blend);
        if (snap) setTelemetry(snap);
        mgr.renderNow();
        return snap;
      },
      setManualFaults: (patch: Partial<CompareFaultDeltas>, dynamic = true) => {
        setFaultTab('manual');
        setSelectedFaultClipId(null);
        setFaultBlend(0);
        mgr.setRealFaultVariant(null, 0);
        const nextFaults: CompareFaultDeltas = {
          ...DEFAULT_FAULTS,
          ...patch,
          dynamicCoupling: dynamic,
        };
        faultsRef.current = nextFaults;
        setFaults(nextFaults);
        const snap = mgr.setFaults(nextFaults);
        const frameSnap = mgr.setFrame(progressRef.current);
        if (frameSnap ?? snap) setTelemetry(frameSnap ?? snap);
        mgr.renderNow();
        return frameSnap ?? snap;
      },
      setPaused: (paused: boolean) => {
        isPlayingRef.current = !paused;
        setIsPlaying(!paused);
      },
      seekNormTime: (tNorm: number) => {
        const wrapped = ((tNorm % 1) + 1) % 1;
        progressRef.current = wrapped;
        setProgress(wrapped);
        const snap = mgr.setFrame(wrapped);
        if (snap) setTelemetry(snap);
        mgr.renderNow();
        return snap;
      },
      getCanvasDataUrl: (mimeType = 'image/png') => mgr.getCanvasDataUrl(mimeType),
      getSmplxPosePacket: () => mgr.getSmplxPosePacket(),
    };
    window.__OSTEOFIT_COMPARE__ = api;

    return () => {
      if (window.__OSTEOFIT_COMPARE__ === api) {
        delete window.__OSTEOFIT_COMPARE__;
      }
      mgr.dispose();
      sceneRef.current = null;
    };
  }, []);

  const stopRecording = useCallback(() => {
    if (!recorderRef.current.isRecording()) return;
    cycleTargetRef.current.active = false;
    recorderRef.current.stop();
  }, []);

  useEffect(() => {
    if (!ready) return;
    let raf = 0;
    let last = performance.now();

    const step = (now: number) => {
      raf = requestAnimationFrame(step);
      const dt = Math.min(0.08, (now - last) / 1000);
      last = now;

      if (!isPlayingRef.current) return;
      const dur = Math.max(0.5, activeClipRef.current?.duration ?? 1.5);
      const delta = (dt * speedRef.current) / dur;
      let next = progressRef.current + delta;

      if (cycleTargetRef.current.active) {
        cycleTargetRef.current.accumulated += delta;
        if (cycleTargetRef.current.accumulated >= cycleTargetRef.current.target) {
          cycleTargetRef.current.active = false;
          stopRecording();
        }
      }

      if (next >= 1) next -= Math.floor(next);
      progressRef.current = next;
      setProgress(next);

      const snap = sceneRef.current?.setFrame(next);
      if (snap) setTelemetry(snap);
    };

    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [ready, stopRecording]);

  const handleSelectClip = (id: string) => {
    setActiveClipId(id);
    setSelectedFaultClipId(null);
    setFaultBlend(1.0);
    const cleanFaults: CompareFaultDeltas = { ...DEFAULT_FAULTS, dynamicCoupling: faults.dynamicCoupling };
    setFaults(cleanFaults);
    progressRef.current = 0;
    setProgress(0);
    sceneRef.current?.setFaults(cleanFaults);
    sceneRef.current?.setClip(id);
    const snap = sceneRef.current?.setFrame(0);
    if (snap) setTelemetry(snap);
  };

  const handleScrub = (val: number) => {
    progressRef.current = val;
    setProgress(val);
    const snap = sceneRef.current?.setFrame(val);
    if (snap) setTelemetry(snap);
  };

  const handleSelectRealFault = (clipId: string | null, blend = 1.0) => {
    const cleanFaults: CompareFaultDeltas = { ...DEFAULT_FAULTS, dynamicCoupling: faults.dynamicCoupling };
    setFaults(cleanFaults);
    sceneRef.current?.setFaults(cleanFaults);
    setSelectedFaultClipId(clipId);
    setFaultBlend(blend);
    const snap = sceneRef.current?.setRealFaultVariant(clipId, blend);
    if (snap) setTelemetry(snap);
  };

  const handleRealBlendChange = (pct: number) => {
    const blend = Math.max(0, Math.min(1, pct / 100));
    const variants = activeClipRef.current?.faultVariants ?? [];
    const targetId = selectedFaultClipId ?? variants[0]?.clipId ?? null;
    if (!targetId) return;
    if (selectedFaultClipId !== targetId) {
      const cleanFaults: CompareFaultDeltas = { ...DEFAULT_FAULTS, dynamicCoupling: faults.dynamicCoupling };
      setFaults(cleanFaults);
      sceneRef.current?.setFaults(cleanFaults);
      setSelectedFaultClipId(targetId);
    }
    setFaultBlend(blend);
    const snap = sceneRef.current?.setRealFaultVariant(targetId, blend);
    if (snap) setTelemetry(snap);
  };

  const handleFaultChange = (key: keyof Omit<CompareFaultDeltas, 'dynamicCoupling'>, val: number) => {
    if (selectedFaultClipId) {
      setSelectedFaultClipId(null);
      sceneRef.current?.setRealFaultVariant(null, 0);
    }
    const next = { ...faults, [key]: val };
    setFaults(next);
    const snap = sceneRef.current?.setFaults(next);
    if (snap) setTelemetry(snap);
  };

  const handleApplyFaultPreset = (preset: FaultPresetOption) => {
    if (selectedFaultClipId) {
      setSelectedFaultClipId(null);
      sceneRef.current?.setRealFaultVariant(null, 0);
    }
    const next: CompareFaultDeltas = {
      ...DEFAULT_FAULTS,
      dynamicCoupling: faults.dynamicCoupling,
      ...preset.patch,
    };
    setFaults(next);
    const snap = sceneRef.current?.setFaults(next);
    if (snap) setTelemetry(snap);
  };

  const handleToggleDynamicCoupling = (dynamicCoupling: boolean) => {
    const next = { ...faults, dynamicCoupling };
    setFaults(next);
    const snap = sceneRef.current?.setFaults(next);
    if (snap) setTelemetry(snap);
  };

  const handleResetFaults = () => {
    setSelectedFaultClipId(null);
    setFaultBlend(1.0);
    sceneRef.current?.setRealFaultVariant(null, 0);
    const next: CompareFaultDeltas = { ...DEFAULT_FAULTS, dynamicCoupling: faults.dynamicCoupling };
    setFaults(next);
    const snap = sceneRef.current?.setFaults(next);
    if (snap) setTelemetry(snap);
  };

  const handleStartRecord = async (options: VideoRecordOptions) => {
    const scene = sceneRef.current;
    if (!scene) return;
    setExportModalOpen(false);
    setIsRecording(true);
    setRecordingSec(0);
    if (options.mode === 'cycle') {
      progressRef.current = 0;
      setProgress(0);
      scene.setFrame(0);
      setIsPlaying(true);
      cycleTargetRef.current = { active: true, accumulated: 0, target: options.cycles };
    } else {
      cycleTargetRef.current.active = false;
    }
    try {
      const res = await recorderRef.current.start(scene, options, (sec) => setRecordingSec(sec));
      setIsRecording(false);
      setRecordingSec(0);
      setToast(`对比视频已导出: ${res.filename} (${res.durationSec.toFixed(1)}s)`);
    } catch (err) {
      setIsRecording(false);
      cycleTargetRef.current.active = false;
      setToast(err instanceof Error ? err.message : '录制失败');
    }
  };

  const activeClip = clips.find((c) => c.id === activeClipId) ?? clips[0];
  const osCoords = telemetry?.opensim;
  const mhrAngles = telemetry?.mhr;
  const osMet = telemetry?.opensimMetrics;
  const mhrMet = telemetry?.mhrMetrics;
  const effFaults = telemetry?.effectiveFaults ?? null;
  const faultPresets = useMemo(() => getFaultPresetsForClip(activeClip), [activeClip]);
  const riskTags = useMemo(() => getBiomechanicalRisks(effFaults), [effFaults]);
  const hasAnySliderFault = SLIDER_SPECS.some((s) => faults[s.key] !== 0);

  return (
    <div style={{ flex: 1, display: 'flex', minHeight: 0, overflow: 'hidden' }}>
      {/* Left Rail: Motion Selection, Layout, Camera, MHR Mode */}
      <aside
        style={{
          width: 268,
          background: 'rgba(13, 19, 31, 0.96)',
          borderRight: '1px solid var(--border-subtle)',
          display: 'flex',
          flexDirection: 'column',
          minHeight: 0,
          overflowY: 'auto',
          padding: 10,
          gap: 10,
          flexShrink: 0,
        }}
      >
        {/* Real Lab Motion Clips with Category Pills & Search */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: 11, fontWeight: 700, color: '#94a3b8', letterSpacing: '0.03em' }}>
              真实光学动捕动作库
            </span>
            <span style={{ fontSize: 10, color: '#64748b' }}>
              {filteredClips.length}/{clips.length}
            </span>
          </div>

          {/* Search box */}
          <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
            <Search size={12} color="#64748b" style={{ position: 'absolute', left: 8, pointerEvents: 'none' }} />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="搜索动作名称 / 英文 / 来源..."
              style={{
                width: '100%',
                padding: '5px 24px 5px 26px',
                borderRadius: 6,
                border: '1px solid var(--border-subtle)',
                background: 'rgba(15, 23, 42, 0.85)',
                color: '#e2e8f0',
                fontSize: 11,
                outline: 'none',
              }}
            />
            {searchQuery && (
              <button
                onClick={() => setSearchQuery('')}
                title="清空搜索"
                style={{
                  position: 'absolute',
                  right: 5,
                  background: 'transparent',
                  border: 'none',
                  color: '#94a3b8',
                  cursor: 'pointer',
                  padding: 2,
                  display: 'flex',
                }}
              >
                <X size={11} />
              </button>
            )}
          </div>

          {/* Category filter pills */}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
            {CATEGORY_FILTERS.map((cat) => {
              const active = categoryFilter === cat;
              const cnt = categoryCounts[cat] ?? 0;
              return (
                <button
                  key={cat}
                  onClick={() => setCategoryFilter(cat)}
                  style={{
                    padding: '3px 7px',
                    fontSize: 10.5,
                    borderRadius: 999,
                    cursor: 'pointer',
                    border: active ? '1px solid rgba(56, 189, 248, 0.7)' : '1px solid var(--border-subtle)',
                    background: active ? 'rgba(56, 189, 248, 0.2)' : 'rgba(20, 28, 44, 0.6)',
                    color: active ? '#7dd3fc' : '#94a3b8',
                    fontWeight: active ? 600 : 400,
                    whiteSpace: 'nowrap',
                  }}
                >
                  {cat} {cnt > 0 ? `(${cnt})` : ''}
                </button>
              );
            })}
          </div>

          {/* Scrollable exercise list */}
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: 4,
              maxHeight: '30vh',
              minHeight: 132,
              overflowY: 'auto',
              paddingRight: 2,
            }}
          >
            {filteredClips.length === 0 ? (
              <div style={{ fontSize: 11, color: '#64748b', textAlign: 'center', padding: '16px 8px' }}>
                无匹配动作，请调整筛选条件
              </div>
            ) : (
              filteredClips.map((c) => {
                const active = c.id === activeClipId;
                const catColor =
                  c.category === '上肢'
                    ? '#c4b5fd'
                    : c.category === '核心与全身'
                      ? '#6ee7b7'
                      : '#7dd3fc';
                return (
                  <button
                    key={c.id}
                    onClick={() => handleSelectClip(c.id)}
                    style={{
                      textAlign: 'left',
                      padding: '6px 8px',
                      borderRadius: 7,
                      border: active ? '1px solid rgba(56, 189, 248, 0.65)' : '1px solid var(--border-subtle)',
                      background: active ? 'rgba(56, 189, 248, 0.14)' : 'rgba(20, 28, 44, 0.72)',
                      color: active ? '#f0f9ff' : '#cbd5e1',
                      cursor: 'pointer',
                      flexShrink: 0,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4 }}>
                      <span
                        style={{
                          fontSize: 12,
                          fontWeight: 600,
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {c.name}
                      </span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 3, flexShrink: 0 }}>
                        {c.faultVariants.length > 0 && (
                          <span
                            style={{
                              fontSize: 9,
                              color: '#fcd34d',
                              background: 'rgba(245, 158, 11, 0.16)',
                              border: '1px solid rgba(245, 158, 11, 0.4)',
                              padding: '1px 4px',
                              borderRadius: 4,
                            }}
                          >
                            实采错姿
                          </span>
                        )}
                        <span
                          style={{
                            fontSize: 9.5,
                            color: catColor,
                            background: 'rgba(15, 23, 42, 0.75)',
                            border: '1px solid rgba(148, 163, 184, 0.2)',
                            padding: '1px 5px',
                            borderRadius: 4,
                          }}
                        >
                          {c.category}
                        </span>
                      </div>
                    </div>
                    <div
                      style={{
                        fontSize: 10,
                        color: '#94a3b8',
                        marginTop: 2,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {c.duration.toFixed(2)}s · {c.sourceLabel || 'OpenSim+MHR 双引擎'}
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </section>

        {/* Layout Switcher */}
        <section>
          <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, fontWeight: 700, color: '#94a3b8', marginBottom: 6 }}>
            <Layers size={12} />
            <span>双方案视图模式</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 5 }}>
            {LAYOUT_OPTIONS.map((opt) => {
              const active = layout === opt.id;
              return (
                <button
                  key={opt.id}
                  onClick={() => {
                    setLayout(opt.id);
                    sceneRef.current?.setLayout(opt.id);
                  }}
                  style={{
                    padding: '6px 8px',
                    fontSize: 11.5,
                    borderRadius: 6,
                    cursor: 'pointer',
                    border: active ? '1px solid rgba(56, 189, 248, 0.65)' : '1px solid var(--border-subtle)',
                    background: active ? 'rgba(56, 189, 248, 0.18)' : 'rgba(20, 28, 44, 0.6)',
                    color: active ? '#7dd3fc' : '#cbd5e1',
                    fontWeight: active ? 600 : 400,
                  }}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </section>

        {/* Camera Presets */}
        <section>
          <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, fontWeight: 700, color: '#94a3b8', marginBottom: 6 }}>
            <Camera size={12} />
            <span>镜头视角（含足部落地特写）</span>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
            {CAMERA_OPTIONS.map((cam) => (
              <button
                key={cam.id}
                onClick={() => sceneRef.current?.setCameraPreset(cam.id)}
                style={{
                  padding: '5px 8px',
                  fontSize: 11.5,
                  borderRadius: 6,
                  cursor: 'pointer',
                  border:
                    cam.id === 'feet'
                      ? '1px solid rgba(16, 185, 129, 0.45)'
                      : '1px solid var(--border-subtle)',
                  background:
                    cam.id === 'feet' ? 'rgba(16, 185, 129, 0.12)' : 'rgba(20, 28, 44, 0.6)',
                  color: cam.id === 'feet' ? '#6ee7b7' : '#cbd5e1',
                  fontWeight: cam.id === 'feet' ? 600 : 400,
                }}
              >
                {cam.label}
              </button>
            ))}
          </div>
        </section>

        {/* MHR Display Options */}
        <section>
          <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, fontWeight: 700, color: '#94a3b8', marginBottom: 6 }}>
            <Eye size={12} />
            <span>方案 3 (MHR) 渲染样式</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {MHR_VISUAL_OPTIONS.map((opt) => {
              const active = mhrVisual === opt.id;
              return (
                <button
                  key={opt.id}
                  onClick={() => {
                    setMhrVisual(opt.id);
                    sceneRef.current?.setMhrVisualMode(opt.id);
                  }}
                  style={{
                    textAlign: 'left',
                    padding: '6px 9px',
                    fontSize: 11.5,
                    borderRadius: 6,
                    cursor: 'pointer',
                    border: active ? '1px solid rgba(167, 139, 250, 0.7)' : '1px solid var(--border-subtle)',
                    background: active ? 'rgba(139, 92, 246, 0.18)' : 'rgba(20, 28, 44, 0.6)',
                    color: active ? '#ddd6fe' : '#cbd5e1',
                    fontWeight: active ? 600 : 400,
                  }}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 11.5, color: '#cbd5e1', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={showFootMarkers}
                onChange={(e) => {
                  setShowFootMarkers(e.target.checked);
                  sceneRef.current?.setShowFootMarkers(e.target.checked);
                }}
              />
              <Footprints size={12} color="#34d399" />
              <span>显示 OpenSim 足底落地基准圈</span>
            </label>
            <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 11.5, color: '#cbd5e1', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={showHudLabels}
                onChange={(e) => {
                  setShowHudLabels(e.target.checked);
                  sceneRef.current?.setShowHudLabels(e.target.checked);
                }}
              />
              <Activity size={12} color="#38bdf8" />
              <span>显示头顶引擎参数铭牌</span>
            </label>
          </div>
        </section>

        {/* Fit3D 47-Exercise Batch Pipeline Card */}
        <section
          style={{
            marginTop: 'auto',
            padding: 10,
            borderRadius: 8,
            background: 'rgba(15, 23, 42, 0.85)',
            border: '1px solid rgba(56, 189, 248, 0.25)',
          }}
        >
          <div style={{ fontSize: 11.5, fontWeight: 700, color: '#7dd3fc', marginBottom: 4 }}>
            Fit3D 47 健身动作批处理入口
          </div>
          <div style={{ fontSize: 10.5, color: '#94a3b8', lineHeight: 1.45 }}>
            Fit3D Training Set 解压至 <code style={{ color: '#e2e8f0' }}>data/fit3d/</code> 后，运行下方命令可一键批量求解并同步导入两种方案：
          </div>
          <pre
            style={{
              margin: '6px 0 0',
              padding: 6,
              borderRadius: 5,
              background: '#090d16',
              color: '#a7f3d0',
              fontSize: 9.5,
              overflowX: 'auto',
              whiteSpace: 'pre-wrap',
              wordBreak: 'break-all',
            }}
          >
            conda run -n osteofit_bio python scripts/process_fit3d.py
          </pre>
        </section>
      </aside>

      {/* Center 3D Viewport + Playback Dock */}
      <main style={{ flex: 1, position: 'relative', minWidth: 0, height: '100%', background: '#0b1018' }}>
        <div ref={viewportRef} style={{ width: '100%', height: '100%' }} />
        <canvas
          ref={hudCanvasRef}
          style={{ position: 'absolute', inset: 0, pointerEvents: 'none', zIndex: 5 }}
        />

        {!ready && !error && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              background: 'rgba(11, 16, 24, 0.88)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 10,
              zIndex: 25,
              color: '#e2e8f0',
              fontSize: 13,
            }}
          >
            <Loader2 size={28} color="#38bdf8" className="animate-spin" />
            <div>正在加载 OpenSim 4.6 解剖骨骼与 Meta MHR v1.2 127关节蒙皮模型...</div>
          </div>
        )}

        {error && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              background: 'rgba(11, 16, 24, 0.9)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#fca5a5',
              fontSize: 13.5,
              zIndex: 25,
            }}
          >
            {error}
          </div>
        )}

        {showHudLabels && (
          <div
            style={{
              position: 'absolute',
              top: 12,
              left: 14,
              fontSize: 11,
              color: 'rgba(148, 163, 184, 0.9)',
              background: 'rgba(11, 16, 24, 0.72)',
              padding: '4px 10px',
              borderRadius: 999,
              border: '1px solid rgba(148, 163, 184, 0.16)',
              pointerEvents: 'none',
              zIndex: 8,
            }}
          >
            左键旋转 · 滚轮缩放 · 右键平移 · 右侧可切换开源真实错误动捕或微调姿势
          </div>
        )}

        {/* Non-reflowing Viewport HUD for Live Biomechanical Risk Tags */}
        {(riskTags.length > 0 || (hasAnySliderFault && faults.dynamicCoupling && (effFaults?.depthFactor ?? 0) < 0.15)) && (
          <div
            style={{
              position: 'absolute',
              top: 42,
              left: 14,
              display: 'flex',
              flexWrap: 'wrap',
              gap: 5,
              maxWidth: '72%',
              pointerEvents: 'none',
              zIndex: 9,
            }}
          >
            {riskTags.map((tag) => (
              <span
                key={tag.id}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                  fontSize: 10.5,
                  fontWeight: 600,
                  padding: '3px 8px',
                  borderRadius: 999,
                  background: tag.level === 'danger' ? 'rgba(127, 29, 29, 0.85)' : 'rgba(120, 53, 15, 0.85)',
                  border:
                    tag.level === 'danger'
                      ? '1px solid rgba(239, 68, 68, 0.75)'
                      : '1px solid rgba(245, 158, 11, 0.7)',
                  color: tag.level === 'danger' ? '#fecaca' : '#fde68a',
                  backdropFilter: 'blur(6px)',
                }}
              >
                <AlertTriangle size={11} />
                {tag.label}
              </span>
            ))}
            {riskTags.length === 0 && hasAnySliderFault && faults.dynamicCoupling && (
              <span
                style={{
                  fontSize: 10.5,
                  color: '#bae6fd',
                  background: 'rgba(12, 74, 110, 0.78)',
                  border: '1px solid rgba(56, 189, 248, 0.45)',
                  padding: '3px 8px',
                  borderRadius: 999,
                  backdropFilter: 'blur(6px)',
                }}
              >
                已武装深度耦合 · 屈曲/下蹲时自动显现
              </span>
            )}
          </div>
        )}

        {isRecording && (
          <div
            style={{
              position: 'absolute',
              top: 12,
              right: 14,
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              background: 'rgba(127, 29, 29, 0.88)',
              border: '1px solid rgba(239, 68, 68, 0.7)',
              color: '#fecaca',
              fontSize: 12,
              fontWeight: 600,
              padding: '5px 12px',
              borderRadius: 999,
              zIndex: 20,
            }}
          >
            <span>录制中 {recordingSec.toFixed(1)}s</span>
            <button
              onClick={stopRecording}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                background: '#ef4444',
                border: 'none',
                color: '#fff',
                borderRadius: 999,
                padding: '2px 8px',
                fontSize: 11,
                cursor: 'pointer',
              }}
            >
              <Square size={10} fill="currentColor" /> 停止
            </button>
          </div>
        )}

        {/* Bottom Playback Dock */}
        <div
          style={{
            position: 'absolute',
            left: 16,
            right: 16,
            bottom: 14,
            background: 'rgba(13, 19, 31, 0.9)',
            backdropFilter: 'blur(10px)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 12,
            padding: '8px 14px',
            display: 'flex',
            alignItems: 'center',
            gap: 12,
            zIndex: 12,
          }}
        >
          <button
            onClick={() => setIsPlaying((p) => !p)}
            style={{
              width: 32,
              height: 32,
              borderRadius: 8,
              border: '1px solid rgba(56, 189, 248, 0.5)',
              background: 'rgba(56, 189, 248, 0.16)',
              color: '#7dd3fc',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
              flexShrink: 0,
            }}
            title={isPlaying ? '暂停' : '播放'}
          >
            {isPlaying ? <Pause size={15} /> : <Play size={15} />}
          </button>

          <input
            type="range"
            min={0}
            max={1}
            step={0.005}
            value={progress}
            onChange={(e) => handleScrub(parseFloat(e.target.value))}
            style={{ flex: 1, accentColor: '#38bdf8', cursor: 'pointer' }}
          />

          <span style={{ fontSize: 11.5, color: '#94a3b8', fontVariantNumeric: 'tabular-nums', minWidth: 74 }}>
            {((activeClip?.duration ?? 1) * progress).toFixed(2)}s / {(activeClip?.duration ?? 1).toFixed(2)}s
          </span>

          <div style={{ display: 'flex', gap: 3 }}>
            {[0.25, 0.5, 1.0].map((sp) => (
              <button
                key={sp}
                onClick={() => setSpeed(sp)}
                style={{
                  padding: '3px 7px',
                  fontSize: 11,
                  borderRadius: 5,
                  cursor: 'pointer',
                  border: speed === sp ? '1px solid rgba(56, 189, 248, 0.6)' : '1px solid var(--border-subtle)',
                  background: speed === sp ? 'rgba(56, 189, 248, 0.18)' : 'transparent',
                  color: speed === sp ? '#7dd3fc' : '#94a3b8',
                }}
              >
                {sp}x
              </button>
            ))}
          </div>

          <button
            onClick={() => setExportModalOpen(true)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 5,
              padding: '6px 11px',
              borderRadius: 8,
              border: '1px solid rgba(56, 189, 248, 0.4)',
              background: 'linear-gradient(135deg, #0284c7, #2563eb)',
              color: '#fff',
              fontSize: 11.5,
              fontWeight: 600,
              cursor: 'pointer',
              flexShrink: 0,
            }}
          >
            <Video size={13} />
            <span>导出对比视频</span>
          </button>
        </div>
      </main>

      {/* Right Panel: Quantitative Metrics + Synchronized Fault Sliders */}
      <aside
        style={{
          width: 312,
          background: 'rgba(13, 19, 31, 0.96)',
          borderLeft: '1px solid var(--border-subtle)',
          display: 'flex',
          flexDirection: 'column',
          minHeight: 0,
          overflowY: 'auto',
          padding: 12,
          gap: 12,
          flexShrink: 0,
        }}
      >
        {/* Architecture & Accuracy Comparison Table */}
        <section>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: '#f1f5f9' }}>双方案量化参数对比</span>
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                fontSize: 10,
                color: '#6ee7b7',
                background: 'rgba(16, 185, 129, 0.14)',
                border: '1px solid rgba(16, 185, 129, 0.35)',
                padding: '2px 6px',
                borderRadius: 999,
              }}
            >
              <CheckCircle2 size={10} /> 同源真实数据
            </span>
          </div>

          <div
            style={{
              borderRadius: 8,
              border: '1px solid var(--border-subtle)',
              background: 'rgba(15, 23, 42, 0.72)',
              overflow: 'hidden',
              fontSize: 11,
            }}
          >
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: '86px 1fr 1fr',
                background: 'rgba(30, 41, 59, 0.8)',
                padding: '6px 8px',
                fontWeight: 700,
                color: '#cbd5e1',
              }}
            >
              <span>对比项</span>
              <span style={{ color: '#7dd3fc' }}>方案1 OpenSim</span>
              <span style={{ color: '#ddd6fe' }}>方案3 MHR</span>
            </div>
            {[
              ['骨骼结构', `${osMet?.bodyCount ?? 22}刚体 / 81骨`, `${mhrMet?.jointCount ?? 127}关节 + 蒙皮`],
              ['核心机理', 'Simbody物理/髌骨', 'LBS体表形变/全手'],
              ['足部水平滑移', `${osMet?.footSlideMm ?? '-'} mm`, `${mhrMet?.footSlideMm ?? '-'} mm`],
              ['足部垂直起伏', `${osMet?.footVerticalMm ?? '-'} mm`, `${mhrMet?.footVerticalMm ?? '-'} mm`],
              ['峰值屈膝角', `${osMet?.maxKneeFlexDeg ?? '-'}°`, `${mhrMet?.maxKneeFlexDeg ?? '-'}°`],
              ['关节还原精度', '实验室原生基准', `MPJPE ${mhrMet?.mpjpeMm ?? '-'}mm`],
              ['开源协议', 'Apache 2.0 商用', 'Apache 2.0 商用'],
            ].map(([k, v1, v3], idx) => (
              <div
                key={k}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '86px 1fr 1fr',
                  padding: '5px 8px',
                  borderTop: idx === 0 ? 'none' : '1px solid rgba(51, 65, 85, 0.45)',
                  color: '#e2e8f0',
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                <span style={{ color: '#94a3b8' }}>{k}</span>
                <span>{v1}</span>
                <span>{v3}</span>
              </div>
            ))}
          </div>
        </section>

        {/* Live Frame Angle Comparison */}
        <section>
          <div style={{ fontSize: 11.5, fontWeight: 700, color: '#f1f5f9', marginBottom: 6 }}>
            当前帧实时关节角对照
          </div>
          <div
            style={{
              borderRadius: 8,
              border: '1px solid var(--border-subtle)',
              background: 'rgba(15, 23, 42, 0.72)',
              padding: 8,
              display: 'flex',
              flexDirection: 'column',
              gap: 5,
              fontSize: 11,
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            {[
              ['右髋屈曲', osCoords?.hipFlexR, mhrAngles?.hipFlexR],
              ['右膝屈曲', osCoords?.kneeFlexR, mhrAngles?.kneeFlexR],
              ['右踝背屈', osCoords?.ankleDorsiR, mhrAngles?.ankleDorsiR],
              ['腰椎前屈', osCoords?.lumbarExt, mhrAngles?.lumbarExt],
              ['右肩前屈', osCoords?.armFlexR, null],
              ['前臂旋前', osCoords?.proSupR, null],
            ].map(([label, v1, v3]) => (
              <div
                key={String(label)}
                style={{ display: 'grid', gridTemplateColumns: '76px 1fr 1fr', alignItems: 'center' }}
              >
                <span style={{ color: '#94a3b8' }}>{label}</span>
                <span style={{ color: '#7dd3fc', fontWeight: 600 }}>
                  {v1 !== undefined && v1 !== null ? `${Number(v1).toFixed(1)}°` : '—'}
                </span>
                <span style={{ color: '#ddd6fe', fontWeight: 600 }}>
                  {v3 !== undefined && v3 !== null ? `${Number(v3).toFixed(1)}°` : '—'}
                </span>
              </div>
            ))}
          </div>
        </section>

        {/* Fault Posture Panel: Primary Real Open-Source Fault Playback + Secondary Manual Tuning */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 11.5, fontWeight: 700, color: '#f1f5f9' }}>
              <Sliders size={12} color="#f59e0b" />
              错误姿势对比与分析
            </span>
            <button
              onClick={handleResetFaults}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                fontSize: 10.5,
                padding: '3px 7px',
                borderRadius: 5,
                border: '1px solid var(--border-subtle)',
                background: 'rgba(30, 41, 59, 0.7)',
                color: '#cbd5e1',
                cursor: 'pointer',
              }}
            >
              <RotateCcw size={10} /> 重置
            </button>
          </div>

          {/* Primary vs Secondary Mode Tabs */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: 4,
              padding: 3,
              borderRadius: 7,
              background: 'rgba(15, 23, 42, 0.85)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <button
              onClick={() => setFaultTab('real')}
              style={{
                padding: '5px 6px',
                fontSize: 10.5,
                borderRadius: 5,
                border: 'none',
                cursor: 'pointer',
                background: faultTab === 'real' ? 'rgba(16, 185, 129, 0.22)' : 'transparent',
                color: faultTab === 'real' ? '#6ee7b7' : '#94a3b8',
                fontWeight: faultTab === 'real' ? 600 : 400,
                whiteSpace: 'nowrap',
              }}
            >
              开源真实错误动捕{(activeClip?.faultVariants?.length ?? 0) > 0 ? ` (${activeClip?.faultVariants.length})` : ''}
            </button>
            <button
              onClick={() => setFaultTab('manual')}
              style={{
                padding: '5px 6px',
                fontSize: 10.5,
                borderRadius: 5,
                border: 'none',
                cursor: 'pointer',
                background: faultTab === 'manual' ? 'rgba(245, 158, 11, 0.22)' : 'transparent',
                color: faultTab === 'manual' ? '#fcd34d' : '#94a3b8',
                fontWeight: faultTab === 'manual' ? 600 : 400,
                whiteSpace: 'nowrap',
              }}
            >
              手动微调（非实采）
            </button>
          </div>

          {faultTab === 'real' ? (
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
                padding: 9,
                borderRadius: 8,
                border: '1px solid var(--border-subtle)',
                background: 'rgba(15, 23, 42, 0.72)',
              }}
            >
              {(activeClip?.faultVariants?.length ?? 0) > 0 ? (
                <>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                    <button
                      onClick={() => handleSelectRealFault(null, 0)}
                      style={{
                        padding: '4px 8px',
                        fontSize: 10.5,
                        borderRadius: 6,
                        cursor: 'pointer',
                        border:
                          !selectedFaultClipId || faultBlend === 0
                            ? '1px solid rgba(16, 185, 129, 0.7)'
                            : '1px solid var(--border-subtle)',
                        background:
                          !selectedFaultClipId || faultBlend === 0
                            ? 'rgba(16, 185, 129, 0.16)'
                            : 'rgba(20, 28, 44, 0.65)',
                        color: !selectedFaultClipId || faultBlend === 0 ? '#6ee7b7' : '#cbd5e1',
                        fontWeight: !selectedFaultClipId || faultBlend === 0 ? 600 : 400,
                      }}
                    >
                      标准实测 (0%)
                    </button>
                    {activeClip?.faultVariants.map((fv) => {
                      const active = selectedFaultClipId === fv.clipId && faultBlend > 0;
                      return (
                        <button
                          key={fv.clipId}
                          onClick={() => handleSelectRealFault(fv.clipId, 1.0)}
                          style={{
                            padding: '4px 8px',
                            fontSize: 10.5,
                            borderRadius: 6,
                            cursor: 'pointer',
                            border: active ? '1px solid rgba(245, 158, 11, 0.75)' : '1px solid var(--border-subtle)',
                            background: active ? 'rgba(245, 158, 11, 0.2)' : 'rgba(20, 28, 44, 0.65)',
                            color: active ? '#fde68a' : '#cbd5e1',
                            fontWeight: active ? 600 : 400,
                          }}
                        >
                          {fv.label}
                        </button>
                      );
                    })}
                  </div>

                  {/* Phase-Aligned Quaternion SLERP Transition Slider */}
                  <div>
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        height: 16,
                        lineHeight: '16px',
                        whiteSpace: 'nowrap',
                        fontSize: 10.5,
                        marginBottom: 3,
                      }}
                    >
                      <span style={{ color: '#cbd5e1' }}>真实标准 ↔ 真实错误过渡</span>
                      <span style={{ color: selectedFaultClipId && faultBlend > 0 ? '#fbbf24' : '#6ee7b7', fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
                        {selectedFaultClipId ? `${Math.round(faultBlend * 100)}%` : '0%'}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={1}
                      value={selectedFaultClipId ? Math.round(faultBlend * 100) : 0}
                      onChange={(e) => handleRealBlendChange(parseFloat(e.target.value))}
                      style={{ width: '100%', accentColor: '#f59e0b', cursor: 'pointer' }}
                    />
                  </div>

                  {/* Fixed-height Source & License Metadata Slot */}
                  {(() => {
                    const activeFv =
                      activeClip?.faultVariants.find((v) => v.clipId === selectedFaultClipId) ??
                      activeClip?.faultVariants[0];
                    return activeFv ? (
                      <div
                        style={{
                          padding: '6px 8px',
                          borderRadius: 6,
                          background: 'rgba(9, 13, 22, 0.72)',
                          border: '1px solid rgba(148, 163, 184, 0.14)',
                          fontSize: 10,
                          color: '#94a3b8',
                          lineHeight: 1.45,
                          minHeight: 42,
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4 }}>
                          <span style={{ color: '#e2e8f0', fontWeight: 600 }}>{activeFv.dataset}</span>
                          <span
                            style={{
                              color: '#6ee7b7',
                              background: 'rgba(16, 185, 129, 0.12)',
                              border: '1px solid rgba(16, 185, 129, 0.35)',
                              padding: '0 5px',
                              borderRadius: 4,
                              fontSize: 9.5,
                            }}
                          >
                            {activeFv.license}
                          </span>
                        </div>
                        <div style={{ marginTop: 2, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {activeFv.faultTag ? `${activeFv.faultTag} · ` : ''}试次 {activeFv.trial}
                        </div>
                      </div>
                    ) : null;
                  })()}
                </>
              ) : (
                <div
                  style={{
                    padding: '10px 8px',
                    textAlign: 'center',
                    fontSize: 11,
                    color: '#94a3b8',
                    lineHeight: 1.5,
                  }}
                >
                  <div>当前动作暂无公开配对错误动捕</div>
                  <button
                    onClick={() => setFaultTab('manual')}
                    style={{
                      marginTop: 6,
                      padding: '4px 10px',
                      fontSize: 10.5,
                      borderRadius: 6,
                      border: '1px solid rgba(245, 158, 11, 0.45)',
                      background: 'rgba(245, 158, 11, 0.12)',
                      color: '#fcd34d',
                      cursor: 'pointer',
                    }}
                  >
                    切换至手动微调（非实采）
                  </button>
                </div>
              )}
            </div>
          ) : (
            <>
              {/* Dynamic Depth Coupling Toggle */}
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: '1fr 1fr',
                  gap: 4,
                  padding: 3,
                  borderRadius: 7,
                  background: 'rgba(15, 23, 42, 0.85)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                {[
                  { val: true, label: '随动作动态触发' },
                  { val: false, label: '全程恒定' },
                ].map((opt) => {
                  const active = faults.dynamicCoupling === opt.val;
                  return (
                    <button
                      key={String(opt.val)}
                      onClick={() => handleToggleDynamicCoupling(opt.val)}
                      style={{
                        padding: '4px 6px',
                        fontSize: 10.5,
                        borderRadius: 5,
                        border: 'none',
                        cursor: 'pointer',
                        background: active ? 'rgba(245, 158, 11, 0.24)' : 'transparent',
                        color: active ? '#fcd34d' : '#94a3b8',
                        fontWeight: active ? 600 : 400,
                      }}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>

              {/* Exercise-Specific 1-Click Fault Presets */}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                {faultPresets.map((preset) => {
                  const targetKeys = SLIDER_SPECS.map((s) => s.key);
                  const isMatch = targetKeys.every((k) => faults[k] === (preset.patch[k] ?? 0));
                  const isClean = preset.id === 'clean';
                  return (
                    <button
                      key={preset.id}
                      onClick={() => handleApplyFaultPreset(preset)}
                      style={{
                        padding: '4px 7px',
                        fontSize: 10.5,
                        borderRadius: 6,
                        cursor: 'pointer',
                        border: isMatch
                          ? isClean
                            ? '1px solid rgba(16, 185, 129, 0.65)'
                            : '1px solid rgba(245, 158, 11, 0.7)'
                          : '1px solid var(--border-subtle)',
                        background: isMatch
                          ? isClean
                            ? 'rgba(16, 185, 129, 0.16)'
                            : 'rgba(245, 158, 11, 0.18)'
                          : 'rgba(20, 28, 44, 0.65)',
                        color: isMatch ? (isClean ? '#6ee7b7' : '#fde68a') : '#cbd5e1',
                        fontWeight: isMatch ? 600 : 400,
                      }}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>

              {/* 7 Biomechanical Fault Sliders */}
              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 7,
                  padding: 9,
                  borderRadius: 8,
                  border: '1px solid var(--border-subtle)',
                  background: 'rgba(15, 23, 42, 0.72)',
                }}
              >
                {SLIDER_SPECS.map((item) => {
                  const val = faults[item.key];
                  const effVal = effFaults ? effFaults[item.key] : val;
                  const disabledInProne =
                    effFaults?.isProne &&
                    (item.key === 'kneeValgusDeg' || item.key === 'heelLiftDeg' || item.key === 'trunkLeanDeg');
                  return (
                    <div key={item.key} style={{ opacity: disabledInProne ? 0.45 : 1 }}>
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          height: 16,
                          lineHeight: '16px',
                          whiteSpace: 'nowrap',
                          overflow: 'hidden',
                          fontSize: 10.5,
                          marginBottom: 2,
                        }}
                      >
                        <span style={{ color: '#cbd5e1' }}>{item.label}</span>
                        <span style={{ fontVariantNumeric: 'tabular-nums', display: 'flex', gap: 5 }}>
                          {faults.dynamicCoupling && val !== 0 && !disabledInProne && (
                            <span style={{ color: '#7dd3fc', fontSize: 10 }}>
                              实时 {effVal > 0 ? `+${effVal.toFixed(1)}` : effVal.toFixed(1)}°
                            </span>
                          )}
                          <span style={{ color: val !== 0 ? '#fbbf24' : '#94a3b8', fontWeight: 600 }}>
                            {val > 0 ? `+${val}` : val}°
                          </span>
                        </span>
                      </div>
                      <input
                        type="range"
                        min={item.min}
                        max={item.max}
                        step={1}
                        disabled={Boolean(disabledInProne)}
                        value={val}
                        onChange={(e) => handleFaultChange(item.key, parseFloat(e.target.value))}
                        style={{ width: '100%', accentColor: '#f59e0b', cursor: disabledInProne ? 'not-allowed' : 'pointer' }}
                      />
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </section>
      </aside>

      <VideoExportModal
        open={exportModalOpen}
        exerciseName={`方案对比-${activeClip?.name ?? '动作'}`}
        cycleDurationSec={activeClip?.duration ?? 1.5}
        onClose={() => setExportModalOpen(false)}
        onStartRecord={handleStartRecord}
      />

      {toast && (
        <div
          style={{
            position: 'fixed',
            bottom: 84,
            left: '50%',
            transform: 'translateX(-50%)',
            background: 'rgba(15, 23, 42, 0.95)',
            border: '1px solid rgba(56, 189, 248, 0.5)',
            color: '#f8fafc',
            fontSize: 12.5,
            padding: '8px 16px',
            borderRadius: 9,
            zIndex: 60,
          }}
        >
          {toast}
        </div>
      )}
    </div>
  );
};
