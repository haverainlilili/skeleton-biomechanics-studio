import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Clock,
  Eye,
  Film,
  Grid,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Volume2,
  VolumeX,
  X,
  Zap,
} from 'lucide-react';

type ExperimentVersion = 'v2' | 'v1';
type DisplayMode = 'pk' | 'by-driver' | 'grids';
type V1PostureFilter = 'all' | 'standard' | 'fault';
type V2PostureFilter = 'all' | 'standard' | 'manual_valgus' | 'manual_good_morning';
type ViewFilter = 'all' | 'front' | 'side';
type AthleteFilter = 'all' | 'white' | 'black';

interface RuntimeTelemetry {
  job_id?: string;
  wall_elapsed_sec?: number;
  sec_per_step?: number;
  short_edge?: number;
  steps?: number;
  server_timings?: {
    text_encoding_s?: number;
    visual_encoding_s?: number;
    audio_encoding_s?: number;
    denoising_s?: number;
    decoding_s?: number;
    peak_memory_mb?: number;
  };
  probe?: {
    width?: number;
    height?: number;
    nb_frames?: number;
    duration_s?: number;
    size_kb?: number;
  };
}

interface BenchmarkRecord extends RuntimeTelemetry {
  profile: string;
  path: string;
}

interface VideoTileSpec {
  id: string;
  src: string;
  badge: string;
  badgeTone: 'scheme1' | 'scheme3' | 'h3' | 'fault';
  title: string;
  subtitle: string;
  hasAudio: boolean;
  durationLabel: string;
  runtimeChip?: string;
  detailNote: string;
}

interface LightboxState {
  title: string;
  subtitle: string;
  kind: 'video' | 'image';
  src: string;
  detailNote?: string;
}

const V1_POSTURE_META = {
  standard: {
    label: '标准深蹲（Stanford OpenCap）',
    short: '标准深蹲',
    durationLabel: '4.46s · 107f · 24fps',
    detail: '双脚与肩同宽稳态下蹲、膝尖同向、躯干中立',
  },
  fault: {
    label: '错误深蹲 · UI-PRMD 实采 (m01_s03_e02_inc)',
    short: '错误深蹲 (实采)',
    durationLabel: '5.17s · 124f · 24fps',
    detail: 'UI-PRMD 光学实采错误样本：双臂上举平衡代偿 + 躯干过度前倾塌腰 + 下蹲受限',
  },
} as const;

const V2_POSTURE_META = {
  standard: {
    short: '标准深蹲',
    durationLabel: '4.46s · 107f · 24fps',
    detail: '真实全身照驱动的标准徒手深蹲，膝盖与脚尖同向、重心稳态',
  },
  manual_valgus: {
    short: '手动错姿1：动态膝盖内扣 (22°)',
    durationLabel: '4.46s · 107f · 24fps',
    detail: '手动调节 kneeValgusDeg=22°（随动作动态耦合）：下蹲/起身阶段双膝明显向内扣（ACL 高风险力线）',
  },
  manual_good_morning: {
    short: '手动错姿2：早安式过度前倾圆背',
    durationLabel: '4.46s · 107f · 24fps',
    detail: '手动调节 trunkLeanDeg=22° + lumbarFlexDeg=18°：蹲底胸廓大幅前倾塌腰、髋提前抬升',
  },
} as const;

const VIEW_LABELS = {
  front: '正面视角',
  side: '侧面视角',
} as const;

const ATHLETE_LABELS = {
  white: '白人运动员 (White)',
  black: '黑人运动员 (Black)',
} as const;

const V1_CONTACT_SHEETS = [
  {
    id: 'v1_standard_squat_grid',
    title: 'V1 标准深蹲 8 段对比图（768×1024 · 50步）',
    subtitle: '纯文本驱动，抽帧相位：0% / 16% / 40% / 64% / 88%',
    src: '/h3-squat-experiment/contact_sheets/standard_squat_grid.png',
  },
  {
    id: 'v1_fault_squat_grid',
    title: 'V1 UI-PRMD 错误深蹲 8 段对比图（768×1024 · 50步）',
    subtitle: '纯文本驱动实采错姿迁移，抽帧相位：0% / 25% / 50% / 75% / 100%',
    src: '/h3-squat-experiment/contact_sheets/fault_squat_grid.png',
  },
  {
    id: 'v1_driving_8_overview',
    title: 'V1 8 段 3D 驱动视频抽帧总览',
    subtitle: 'OpenSim 81 骨 vs Meta MHR 127 关节 + 体表，768×1024 @ 24fps',
    src: '/h3-squat-experiment/contact_sheets/driving_8_overview.png',
  },
  {
    id: 'v1_smoke_test_comparison',
    title: 'V1 Smoke Test 逐相对照',
    subtitle: '3D 驱动与 H3 生成动作对齐验证',
    src: '/h3-squat-experiment/contact_sheets/smoke_test_comparison.png',
  },
] as const;

const V2_CONTACT_SHEETS = [
  {
    id: 'v2_benchmark_speed_vs_realism',
    title: 'V2 速度 × 真实感 3 档基准对照图（768/28步 vs 576/24步 vs 512/22步）',
    subtitle: '真人全身图 <Picture 1> + 膝内扣驱动 <Video 1> 实测对比，最终选用 576×768 · 24步（提速约 2×–4.4×）',
    src: '/h3-realphoto-experiment/contact_sheets/benchmark_speed_vs_realism.png',
  },
  {
    id: 'v2_valgus_grid',
    title: 'V2 手动错姿1：动态膝盖内扣 8 段生成对比图（576×768 · 24步）',
    subtitle: '同一位真人参考图（白人/黑人）精确复现下蹲双膝内扣力线，含单条耗时标注',
    src: '/h3-realphoto-experiment/contact_sheets/v2_valgus_grid.png',
  },
  {
    id: 'v2_good_morning_grid',
    title: 'V2 手动错姿2：早安式前倾圆背 8 段生成对比图（576×768 · 24步）',
    subtitle: '含从正面全身照自动旋转 90° 到侧身俯身塌腰动作的一致性效果',
    src: '/h3-realphoto-experiment/contact_sheets/v2_good_morning_grid.png',
  },
  {
    id: 'v2_standard_grid',
    title: 'V2 标准深蹲 8 段对比图（真人全身照驱动 · 576×768 · 24步）',
    subtitle: '对比方案1 与 方案3 在正面/侧面、白人/黑人真人参考图下的深蹲还原表现',
    src: '/h3-realphoto-experiment/contact_sheets/v2_standard_grid.png',
  },
  {
    id: 'v2_driving_12_overview',
    title: 'V2 12 段 3D 驱动视频总览（标准 + 膝内扣 + 早安式前倾圆背）',
    subtitle: '全部统一对齐 107f (4.46s @ 24fps)，彻底消除 124f 尾帧冗余耗时',
    src: '/h3-realphoto-experiment/contact_sheets/v2_driving_12_overview.png',
  },
] as const;

const V2_REF_PHOTOS = [
  {
    athlete: 'white' as const,
    title: '白人真人全身参考图 (<Picture 1>)',
    subtitle: '普通手机直出质感 · 全身带足底留白',
    src: '/h3-realphoto-experiment/ref_photos/ref_white_fullbody.png',
  },
  {
    athlete: 'black' as const,
    title: '黑人真人全身参考图 (<Picture 1>)',
    subtitle: '自然健身房实拍光线 · 同机位全身构图',
    src: '/h3-realphoto-experiment/ref_photos/ref_black_fullbody.png',
  },
] as const;

const V2_FALLBACK_RUNTIME: Record<string, { wall: number; denoise: number; w: number; h: number; steps: number }> = {
  scheme1_standard_front_white: { wall: 281.3, denoise: 264.37, w: 576, h: 768, steps: 24 },
  scheme1_standard_front_black: { wall: 281.1, denoise: 264.15, w: 576, h: 768, steps: 24 },
  scheme1_standard_side_white: { wall: 280.6, denoise: 264.12, w: 576, h: 768, steps: 24 },
  scheme1_standard_side_black: { wall: 281.0, denoise: 264.15, w: 576, h: 768, steps: 24 },
  scheme3_standard_front_white: { wall: 280.7, denoise: 264.12, w: 576, h: 768, steps: 24 },
  scheme3_standard_front_black: { wall: 280.8, denoise: 264.12, w: 576, h: 768, steps: 24 },
  scheme3_standard_side_white: { wall: 281.1, denoise: 264.13, w: 576, h: 768, steps: 24 },
  scheme3_standard_side_black: { wall: 281.7, denoise: 264.11, w: 576, h: 768, steps: 24 },
  scheme1_manual_valgus_front_white: { wall: 281.0, denoise: 263.51, w: 576, h: 768, steps: 24 },
  scheme1_manual_valgus_front_black: { wall: 280.8, denoise: 263.65, w: 576, h: 768, steps: 24 },
  scheme1_manual_valgus_side_white: { wall: 281.2, denoise: 263.49, w: 576, h: 768, steps: 24 },
  scheme1_manual_valgus_side_black: { wall: 280.6, denoise: 263.47, w: 576, h: 768, steps: 24 },
  scheme3_manual_valgus_front_white: { wall: 298.19, denoise: 270.1, w: 576, h: 768, steps: 24 },
  scheme3_manual_valgus_front_black: { wall: 281.1, denoise: 263.47, w: 576, h: 768, steps: 24 },
  scheme3_manual_valgus_side_white: { wall: 281.9, denoise: 263.46, w: 576, h: 768, steps: 24 },
  scheme3_manual_valgus_side_black: { wall: 281.3, denoise: 263.53, w: 576, h: 768, steps: 24 },
  scheme3_manual_good_morning_side_white: { wall: 280.62, denoise: 263.6, w: 576, h: 768, steps: 24 },
};

function badgeStyle(tone: VideoTileSpec['badgeTone']): React.CSSProperties {
  switch (tone) {
    case 'scheme1':
      return {
        background: 'rgba(14, 165, 233, 0.16)',
        border: '1px solid rgba(56, 189, 248, 0.4)',
        color: '#7dd3fc',
      };
    case 'scheme3':
      return {
        background: 'rgba(139, 92, 246, 0.18)',
        border: '1px solid rgba(167, 139, 250, 0.42)',
        color: '#ddd6fe',
      };
    case 'fault':
      return {
        background: 'rgba(245, 158, 11, 0.16)',
        border: '1px solid rgba(251, 191, 36, 0.42)',
        color: '#fde68a',
      };
    default:
      return {
        background: 'rgba(16, 185, 129, 0.16)',
        border: '1px solid rgba(52, 211, 153, 0.42)',
        color: '#a7f3d0',
      };
  }
}

interface VideoCardProps {
  tile: VideoTileSpec;
  playbackRate: number;
  unmutedId: string | null;
  onToggleMute: (id: string) => void;
  onOpenLightbox: (tile: VideoTileSpec) => void;
  registerVideoRef: (id: string, el: HTMLVideoElement | null) => void;
}

const VideoCard: React.FC<VideoCardProps> = ({
  tile,
  playbackRate,
  unmutedId,
  onToggleMute,
  onOpenLightbox,
  registerVideoRef,
}) => {
  const localRef = useRef<HTMLVideoElement | null>(null);
  const isUnmuted = tile.hasAudio && unmutedId === tile.id;

  const setRef = useCallback(
    (node: HTMLVideoElement | null) => {
      localRef.current = node;
      registerVideoRef(tile.id, node);
      if (node) {
        node.playbackRate = playbackRate;
      }
    },
    [tile.id, registerVideoRef, playbackRate]
  );

  useEffect(() => {
    if (localRef.current) {
      localRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        background: 'rgba(15, 23, 42, 0.84)',
        border: '1px solid rgba(148, 163, 184, 0.18)',
        borderRadius: 12,
        overflow: 'hidden',
        minWidth: 0,
      }}
    >
      <div
        style={{
          padding: '8px 10px',
          borderBottom: '1px solid rgba(148, 163, 184, 0.12)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 6,
          background: 'rgba(15, 21, 33, 0.92)',
        }}
      >
        <span
          style={{
            ...badgeStyle(tile.badgeTone),
            fontSize: 10.5,
            fontWeight: 600,
            padding: '2px 7px',
            borderRadius: 999,
            whiteSpace: 'nowrap',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
          }}
        >
          {tile.badge}
        </span>
        {tile.runtimeChip ? (
          <span
            style={{
              fontSize: 10,
              color: '#6ee7b7',
              background: 'rgba(16, 185, 129, 0.12)',
              border: '1px solid rgba(16, 185, 129, 0.3)',
              borderRadius: 999,
              padding: '1px 6px',
              whiteSpace: 'nowrap',
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            {tile.runtimeChip}
          </span>
        ) : (
          <span style={{ fontSize: 10, color: '#94a3b8', whiteSpace: 'nowrap' }}>{tile.durationLabel.split(' · ')[0]}</span>
        )}
      </div>

      <div
        style={{
          position: 'relative',
          width: '100%',
          aspectRatio: '3 / 4',
          background: '#05080f',
          overflow: 'hidden',
        }}
      >
        <video
          ref={setRef}
          src={tile.src}
          autoPlay
          loop
          muted={!isUnmuted}
          playsInline
          preload="metadata"
          style={{
            width: '100%',
            height: '100%',
            objectFit: 'contain',
            display: 'block',
            cursor: 'pointer',
          }}
          onClick={() => onOpenLightbox(tile)}
        />

        <div
          style={{
            position: 'absolute',
            right: 8,
            bottom: 8,
            display: 'flex',
            alignItems: 'center',
            gap: 6,
          }}
        >
          {tile.hasAudio && (
            <button
              type="button"
              title={isUnmuted ? '静音' : '试听 H3 原生健身房音效'}
              onClick={(e) => {
                e.stopPropagation();
                onToggleMute(tile.id);
              }}
              style={{
                border: '1px solid rgba(148, 163, 184, 0.35)',
                background: isUnmuted ? 'rgba(16, 185, 129, 0.9)' : 'rgba(9, 13, 20, 0.78)',
                color: '#f8fafc',
                borderRadius: 7,
                width: 28,
                height: 28,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                cursor: 'pointer',
                backdropFilter: 'blur(6px)',
              }}
            >
              {isUnmuted ? <Volume2 size={14} /> : <VolumeX size={14} />}
            </button>
          )}
          <button
            type="button"
            title="放大精看（支持逐帧拖放与耗时详情）"
            onClick={(e) => {
              e.stopPropagation();
              onOpenLightbox(tile);
            }}
            style={{
              border: '1px solid rgba(148, 163, 184, 0.35)',
              background: 'rgba(9, 13, 20, 0.78)',
              color: '#f8fafc',
              borderRadius: 7,
              width: 28,
              height: 28,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
              backdropFilter: 'blur(6px)',
            }}
          >
            <Maximize2 size={13} />
          </button>
        </div>
      </div>

      <div style={{ padding: '8px 10px', display: 'flex', flexDirection: 'column', gap: 2 }}>
        <div
          style={{
            fontSize: 12,
            fontWeight: 600,
            color: '#f1f5f9',
            whiteSpace: 'nowrap',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
          }}
        >
          {tile.title}
        </div>
        <div
          style={{
            fontSize: 10.5,
            color: '#94a3b8',
            whiteSpace: 'nowrap',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
          }}
        >
          {tile.subtitle}
        </div>
      </div>
    </div>
  );
};

export const H3ShowcaseGallery: React.FC = () => {
  const [experiment, setExperiment] = useState<ExperimentVersion>('v2');
  const [displayMode, setDisplayMode] = useState<DisplayMode>('pk');
  const [v1PostureFilter, setV1PostureFilter] = useState<V1PostureFilter>('all');
  const [v2PostureFilter, setV2PostureFilter] = useState<V2PostureFilter>('all');
  const [viewFilter, setViewFilter] = useState<ViewFilter>('all');
  const [athleteFilter, setAthleteFilter] = useState<AthleteFilter>('all');
  const [activeGridId, setActiveGridId] = useState<string>(V2_CONTACT_SHEETS[0].id);

  const [v2ManifestMap, setV2ManifestMap] = useState<Record<string, RuntimeTelemetry>>({});
  const [benchmarkList, setBenchmarkList] = useState<BenchmarkRecord[]>([]);

  const [isPlayingAll, setIsPlayingAll] = useState(true);
  const [playbackRate, setPlaybackRate] = useState<1 | 0.5>(1);
  const [unmutedId, setUnmutedId] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<LightboxState | null>(null);

  const videoRefs = useRef<Map<string, HTMLVideoElement>>(new Map());

  useEffect(() => {
    let active = true;
    fetch('/h3-realphoto-experiment/manifest.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!active || !data?.generated) return;
        const next: Record<string, RuntimeTelemetry> = {};
        for (const item of data.generated as (RuntimeTelemetry & { name: string })[]) {
          next[item.name] = item;
        }
        setV2ManifestMap(next);
      })
      .catch(() => undefined);

    fetch('/h3-realphoto-experiment/benchmark_manifest.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!active || !Array.isArray(data)) return;
        setBenchmarkList(data as BenchmarkRecord[]);
      })
      .catch(() => undefined);

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    setActiveGridId(experiment === 'v2' ? V2_CONTACT_SHEETS[0].id : V1_CONTACT_SHEETS[0].id);
    setUnmutedId(null);
  }, [experiment]);

  const registerVideoRef = useCallback((id: string, el: HTMLVideoElement | null) => {
    if (el) {
      videoRefs.current.set(id, el);
    } else {
      videoRefs.current.delete(id);
    }
  }, []);

  const handleTogglePlayAll = () => {
    const next = !isPlayingAll;
    setIsPlayingAll(next);
    videoRefs.current.forEach((v) => {
      v.playbackRate = playbackRate;
      if (next) {
        void v.play().catch(() => undefined);
      } else {
        v.pause();
      }
    });
  };

  const handleRestartSync = () => {
    setIsPlayingAll(true);
    videoRefs.current.forEach((v) => {
      v.currentTime = 0;
      v.playbackRate = playbackRate;
      void v.play().catch(() => undefined);
    });
  };

  const handleRateChange = (rate: 1 | 0.5) => {
    setPlaybackRate(rate);
    videoRefs.current.forEach((v) => {
      v.playbackRate = rate;
    });
  };

  const handleToggleMute = (id: string) => {
    setUnmutedId((prev) => (prev === id ? null : id));
  };

  const openVideoLightbox = (tile: VideoTileSpec) => {
    setLightbox({
      title: `${tile.badge} · ${tile.title}`,
      subtitle: `${tile.subtitle} · ${tile.durationLabel}`,
      kind: 'video',
      src: tile.src,
      detailNote: tile.detailNote,
    });
  };

  const makeV1DrivingTile = (scheme: 'scheme1' | 'scheme3', posture: 'standard' | 'fault', view: 'front' | 'side'): VideoTileSpec => {
    const isS1 = scheme === 'scheme1';
    const name = `${scheme}_${posture}_${view}`;
    return {
      id: `v1_drv_${name}`,
      src: `/h3-squat-experiment/driving_videos/${name}.mp4`,
      badge: isS1 ? '方案1 · OpenSim 驱动' : '方案3 · Meta MHR 驱动',
      badgeTone: isS1 ? 'scheme1' : 'scheme3',
      title: isS1 ? '81 块骨刚体驱动视频' : '127 关节 + 体表驱动视频',
      subtitle: `${V1_POSTURE_META[posture].short} · ${VIEW_LABELS[view]}`,
      hasAudio: false,
      durationLabel: V1_POSTURE_META[posture].durationLabel,
      detailNote: V1_POSTURE_META[posture].detail,
    };
  };

  const makeV1GeneratedTile = (
    scheme: 'scheme1' | 'scheme3',
    posture: 'standard' | 'fault',
    view: 'front' | 'side',
    athlete: 'white' | 'black'
  ): VideoTileSpec => {
    const isS1 = scheme === 'scheme1';
    const name = `${scheme}_${posture}_${view}_${athlete}`;
    return {
      id: `v1_gen_${name}`,
      src: `/h3-squat-experiment/generated_videos/${name}.mp4`,
      badge: isS1 ? '方案1 → H3 实拍' : '方案3 → H3 实拍',
      badgeTone: posture === 'fault' ? 'fault' : 'h3',
      title: ATHLETE_LABELS[athlete],
      subtitle: `${isS1 ? '由 OpenSim 驱动' : '由 Meta MHR 驱动'} · 768×1024 · 50步`,
      hasAudio: true,
      durationLabel: V1_POSTURE_META[posture].durationLabel,
      detailNote: `V1 纯文本参考（768×1024, 50 steps, 569s–1303s）· ${V1_POSTURE_META[posture].detail}`,
    };
  };

  const makeV2DrivingTile = (
    scheme: 'scheme1' | 'scheme3',
    posture: 'standard' | 'manual_valgus' | 'manual_good_morning',
    view: 'front' | 'side'
  ): VideoTileSpec => {
    const isS1 = scheme === 'scheme1';
    const name = `${scheme}_${posture}_${view}`;
    return {
      id: `v2_drv_${name}`,
      src: `/h3-realphoto-experiment/driving_videos/${name}.mp4`,
      badge: isS1 ? '方案1 · OpenSim 驱动' : '方案3 · Meta MHR 驱动',
      badgeTone: isS1 ? 'scheme1' : 'scheme3',
      title: isS1 ? '81 块骨刚体驱动视频' : '127 关节 + 体表驱动视频',
      subtitle: `${V2_POSTURE_META[posture].short} · ${VIEW_LABELS[view]}`,
      hasAudio: false,
      durationLabel: V2_POSTURE_META[posture].durationLabel,
      detailNote: V2_POSTURE_META[posture].detail,
    };
  };

  const makeV2GeneratedTile = (
    scheme: 'scheme1' | 'scheme3',
    posture: 'standard' | 'manual_valgus' | 'manual_good_morning',
    view: 'front' | 'side',
    athlete: 'white' | 'black'
  ): VideoTileSpec => {
    const isS1 = scheme === 'scheme1';
    const name = `${scheme}_${posture}_${view}_${athlete}`;
    const live = v2ManifestMap[name];
    const fb = V2_FALLBACK_RUNTIME[name];
    const wall = live?.wall_elapsed_sec ?? fb?.wall;
    const denoise = live?.server_timings?.denoising_s ?? fb?.denoise;
    const w = live?.probe?.width ?? fb?.w ?? 576;
    const h = live?.probe?.height ?? fb?.h ?? 768;
    const steps = live?.steps ?? fb?.steps ?? 24;
    const secPerStep = live?.sec_per_step ?? (denoise ? Number((denoise / steps).toFixed(2)) : undefined);
    const runtimeChip = wall ? `⏱ ${Math.round(wall)}s` : `${w}×${h}`;
    const timingDetail = wall
      ? `总耗时 ${wall}s（去噪 ${denoise ?? '?'}s，${secPerStep ?? '?'}s/步 · ${w}×${h} · ${steps}步${live?.job_id ? ` · job ${live.job_id}` : ''}）`
      : `${w}×${h} · ${steps}步`;
    return {
      id: `v2_gen_${name}`,
      src: `/h3-realphoto-experiment/generated_videos/${name}.mp4`,
      badge: isS1 ? '方案1 → H3 真人实拍' : '方案3 → H3 真人实拍',
      badgeTone: posture === 'standard' ? 'h3' : 'fault',
      title: ATHLETE_LABELS[athlete],
      subtitle: `${w}×${h} · ${steps}步${denoise ? ` · 去噪 ${Math.round(denoise)}s` : ''}`,
      hasAudio: true,
      durationLabel: V2_POSTURE_META[posture].durationLabel,
      runtimeChip,
      detailNote: `${timingDetail}\n${V2_POSTURE_META[posture].detail}`,
    };
  };

  const rowsToRender = useMemo(() => {
    const views: ('front' | 'side')[] = viewFilter === 'all' ? ['front', 'side'] : [viewFilter];
    const athletes: ('white' | 'black')[] = athleteFilter === 'all' ? ['white', 'black'] : [athleteFilter];

    if (experiment === 'v1') {
      const postures: ('standard' | 'fault')[] =
        v1PostureFilter === 'all' ? ['standard', 'fault'] : [v1PostureFilter];
      if (displayMode === 'pk') {
        const rows: { key: string; heading: string; subheading: string; badge: string; tone: 'std' | 'fault'; tiles: VideoTileSpec[] }[] = [];
        for (const p of postures) {
          for (const v of views) {
            for (const a of athletes) {
              rows.push({
                key: `v1_pk_${p}_${v}_${a}`,
                heading: `V1 ${V1_POSTURE_META[p].short} · ${VIEW_LABELS[v]} · ${ATHLETE_LABELS[a]}`,
                subheading: p === 'standard' ? '纯文本描述驱动：OpenSim vs Meta MHR' : 'UI-PRMD 实采错误深蹲迁移对照',
                badge: V1_POSTURE_META[p].durationLabel,
                tone: p === 'standard' ? 'std' : 'fault',
                tiles: [
                  makeV1DrivingTile('scheme1', p, v),
                  makeV1GeneratedTile('scheme1', p, v, a),
                  makeV1DrivingTile('scheme3', p, v),
                  makeV1GeneratedTile('scheme3', p, v, a),
                ],
              });
            }
          }
        }
        return rows;
      }

      const rows: { key: string; heading: string; subheading: string; badge: string; tone: 'std' | 'fault'; tiles: VideoTileSpec[] }[] = [];
      for (const p of postures) {
        for (const s of ['scheme1', 'scheme3'] as const) {
          for (const v of views) {
            rows.push({
              key: `v1_drv_${s}_${p}_${v}`,
              heading: `V1 ${s === 'scheme1' ? '方案1 OpenSim' : '方案3 Meta MHR'} · ${V1_POSTURE_META[p].short} · ${VIEW_LABELS[v]}`,
              subheading: '左：3D 驱动视频 → 中：白人 H3 → 右：黑人 H3',
              badge: V1_POSTURE_META[p].durationLabel,
              tone: p === 'standard' ? 'std' : 'fault',
              tiles: [makeV1DrivingTile(s, p, v), makeV1GeneratedTile(s, p, v, 'white'), makeV1GeneratedTile(s, p, v, 'black')],
            });
          }
        }
      }
      return rows;
    }

    // V2 Real-photo + Manual-fault experiment
    const postures: ('standard' | 'manual_valgus' | 'manual_good_morning')[] =
      v2PostureFilter === 'all' ? ['standard', 'manual_valgus', 'manual_good_morning'] : [v2PostureFilter];
    if (displayMode === 'pk') {
      const rows: { key: string; heading: string; subheading: string; badge: string; tone: 'std' | 'fault'; tiles: VideoTileSpec[] }[] = [];
      for (const p of postures) {
        for (const v of views) {
          for (const a of athletes) {
            rows.push({
              key: `v2_pk_${p}_${v}_${a}`,
              heading: `${V2_POSTURE_META[p].short} · ${VIEW_LABELS[v]} · ${ATHLETE_LABELS[a]}`,
              subheading: V2_POSTURE_META[p].detail,
              badge: V2_POSTURE_META[p].durationLabel,
              tone: p === 'standard' ? 'std' : 'fault',
              tiles: [
                makeV2DrivingTile('scheme1', p, v),
                makeV2GeneratedTile('scheme1', p, v, a),
                makeV2DrivingTile('scheme3', p, v),
                makeV2GeneratedTile('scheme3', p, v, a),
              ],
            });
          }
        }
      }
      return rows;
    }

    const rows: { key: string; heading: string; subheading: string; badge: string; tone: 'std' | 'fault'; tiles: VideoTileSpec[] }[] = [];
    for (const p of postures) {
      for (const s of ['scheme1', 'scheme3'] as const) {
        for (const v of views) {
          rows.push({
            key: `v2_drv_${s}_${p}_${v}`,
            heading: `${s === 'scheme1' ? '方案1（OpenSim 81块骨）' : '方案3（Meta MHR 127关节+体表）'} · ${V2_POSTURE_META[p].short} · ${VIEW_LABELS[v]}`,
            subheading: '左：3D 驱动视频 → 中：白人全身照驱动 H3 → 右：黑人全身照驱动 H3',
            badge: V2_POSTURE_META[p].durationLabel,
            tone: p === 'standard' ? 'std' : 'fault',
            tiles: [makeV2DrivingTile(s, p, v), makeV2GeneratedTile(s, p, v, 'white'), makeV2GeneratedTile(s, p, v, 'black')],
          });
        }
      }
    }
    return rows;
  }, [experiment, displayMode, v1PostureFilter, v2PostureFilter, viewFilter, athleteFilter, v2ManifestMap]);

  const v2TimingStats = useMemo(() => {
    const vals = Object.values(v2ManifestMap)
      .map((v) => v.wall_elapsed_sec)
      .filter((x): x is number => typeof x === 'number' && x > 10);
    if (!vals.length) {
      return { count: Object.keys(V2_FALLBACK_RUNTIME).length, avg: 281.9, min: 280.6, max: 298.2 };
    }
    const sum = vals.reduce((a, b) => a + b, 0);
    return {
      count: vals.length,
      avg: Number((sum / vals.length).toFixed(1)),
      min: Number(Math.min(...vals).toFixed(1)),
      max: Number(Math.max(...vals).toFixed(1)),
    };
  }, [v2ManifestMap]);

  const activeSheets = experiment === 'v2' ? V2_CONTACT_SHEETS : V1_CONTACT_SHEETS;
  const activeGrid = activeSheets.find((g) => g.id === activeGridId) ?? activeSheets[0];

  const pillButtonStyle = (active: boolean, tone: 'cyan' | 'emerald' | 'amber' = 'cyan'): React.CSSProperties => {
    const palette =
      tone === 'emerald'
        ? { bg: 'rgba(16, 185, 129, 0.2)', border: 'rgba(52, 211, 153, 0.5)', text: '#6ee7b7' }
        : tone === 'amber'
          ? { bg: 'rgba(245, 158, 11, 0.2)', border: 'rgba(251, 191, 36, 0.5)', text: '#fde68a' }
          : { bg: 'rgba(56, 189, 248, 0.2)', border: 'rgba(56, 189, 248, 0.52)', text: '#7dd3fc' };
    return {
      border: active ? `1px solid ${palette.border}` : '1px solid rgba(148, 163, 184, 0.16)',
      background: active ? palette.bg : 'rgba(24, 33, 50, 0.72)',
      color: active ? palette.text : '#94a3b8',
      padding: '5px 10px',
      borderRadius: 7,
      fontSize: 11.5,
      fontWeight: active ? 600 : 500,
      cursor: 'pointer',
      display: 'inline-flex',
      alignItems: 'center',
      gap: 5,
      whiteSpace: 'nowrap',
    };
  };

  const benchCards = benchmarkList.length
    ? benchmarkList
    : [
        { profile: 'bench_768_28', short_edge: 768, steps: 28, wall_elapsed_sec: 431.76, sec_per_step: 14.95, server_timings: { denoising_s: 418.58 }, probe: { width: 768, height: 1024 } },
        { profile: 'bench_576_24', short_edge: 576, steps: 24, wall_elapsed_sec: 298.19, sec_per_step: 11.25, server_timings: { denoising_s: 270.1 }, probe: { width: 576, height: 768 } },
        { profile: 'bench_512_22', short_edge: 512, steps: 22, wall_elapsed_sec: 250.21, sec_per_step: 10.17, server_timings: { denoising_s: 223.7 }, probe: { width: 512, height: 672 } },
      ];

  return (
    <div
      style={{
        flex: 1,
        minHeight: 0,
        overflowY: 'auto',
        background: 'radial-gradient(circle at top center, rgba(16, 185, 129, 0.08), transparent 45%), #090d14',
        padding: '16px 22px 44px',
      }}
    >
      <div style={{ maxWidth: 1360, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 14 }}>
        {/* Experiment selector */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            background: 'rgba(15, 21, 33, 0.92)',
            border: '1px solid rgba(148, 163, 184, 0.2)',
            borderRadius: 12,
            padding: '10px 14px',
          }}
        >
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
            <button
              type="button"
              style={pillButtonStyle(experiment === 'v2', 'emerald')}
              onClick={() => setExperiment('v2')}
            >
              <Camera size={13} />
              V2 · 真实全身参考图驱动 + 手动错姿 + 耗时实测（24段）
            </button>
            <button
              type="button"
              style={pillButtonStyle(experiment === 'v1', 'cyan')}
              onClick={() => setExperiment('v1')}
            >
              <Film size={13} />
              V1 · 纯文本描述 + UI-PRMD 实采错姿（16段）
            </button>
          </div>
          <div style={{ fontSize: 11.5, color: '#94a3b8' }}>
            {experiment === 'v2'
              ? `4×H20 GPU 节点 · 实测平均耗时 ${v2TimingStats.avg}s/条（比 V1 提速 2×–4.4×）`
              : '768×1024 · 50步 · 单条 569s–1303s'}
          </div>
        </div>

        {/* Top executive strip */}
        {experiment === 'v2' ? (
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
              gap: 12,
            }}
          >
            {/* Card 1: Real Reference Photos */}
            <div
              style={{
                background: 'rgba(15, 21, 33, 0.88)',
                border: '1px solid rgba(56, 189, 248, 0.26)',
                borderRadius: 12,
                padding: '12px 14px',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5, fontWeight: 700, color: '#7dd3fc' }}>
                <Camera size={15} />
                真实手机实拍全身参考图（&lt;Picture 1&gt; 点击可放大）
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                {V2_REF_PHOTOS.map((ref) => (
                  <div
                    key={ref.athlete}
                    onClick={() =>
                      setLightbox({
                        title: ref.title,
                        subtitle: ref.subtitle,
                        kind: 'image',
                        src: ref.src,
                      })
                    }
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 9,
                      padding: 6,
                      borderRadius: 9,
                      background: 'rgba(9, 13, 20, 0.72)',
                      border: '1px solid rgba(148, 163, 184, 0.2)',
                      cursor: 'zoom-in',
                    }}
                  >
                    <img
                      src={ref.src}
                      alt={ref.title}
                      style={{ width: 45, height: 60, objectFit: 'cover', borderRadius: 6, flexShrink: 0 }}
                    />
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontSize: 11.5, fontWeight: 600, color: '#f1f5f9' }}>
                        {ref.athlete === 'white' ? '白人参考照' : '黑人参考照'}
                      </div>
                      <div style={{ fontSize: 10, color: '#94a3b8', lineHeight: 1.35, marginTop: 2 }}>
                        自然肌理 · 日常衣物 · 含完整足部站位
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Card 2: Speed Benchmark */}
            <div
              style={{
                background: 'rgba(15, 21, 33, 0.88)',
                border: '1px solid rgba(16, 185, 129, 0.28)',
                borderRadius: 12,
                padding: '12px 14px',
                display: 'flex',
                flexDirection: 'column',
                gap: 7,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5, fontWeight: 700, color: '#6ee7b7' }}>
                <Zap size={15} />
                速度 × 真实感基准实测（相比 V1 原版 580s–1303s）
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                {benchCards.map((b) => {
                  const chosen = b.profile === 'bench_576_24';
                  return (
                    <div
                      key={b.profile}
                      onClick={() =>
                        setLightbox({
                          title: `基准对比视频 · ${b.profile}`,
                          subtitle: `${b.probe?.width ?? b.short_edge}×${b.probe?.height ?? '?'} · ${b.steps}步 · 总耗时 ${b.wall_elapsed_sec}s`,
                          kind: 'video',
                          src: `/h3-realphoto-experiment/benchmark_videos/${b.profile}.mp4`,
                          detailNote: `去噪 ${b.server_timings?.denoising_s ?? '?'}s（${b.sec_per_step ?? '?'}s/步）`,
                        })
                      }
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 8,
                        padding: '5px 8px',
                        borderRadius: 7,
                        background: chosen ? 'rgba(16, 185, 129, 0.14)' : 'rgba(9, 13, 20, 0.6)',
                        border: chosen ? '1px solid rgba(52, 211, 153, 0.45)' : '1px solid rgba(148, 163, 184, 0.15)',
                        cursor: 'pointer',
                        fontSize: 11,
                      }}
                    >
                      <span style={{ color: chosen ? '#a7f3d0' : '#cbd5e1', fontWeight: chosen ? 600 : 400 }}>
                        {b.probe?.width}×{b.probe?.height} · {b.steps}步 {chosen ? '（已选用·均衡最快）' : ''}
                      </span>
                      <span style={{ color: chosen ? '#6ee7b7' : '#94a3b8', fontVariantNumeric: 'tabular-nums' }}>
                        ⏱ {b.wall_elapsed_sec}s ({b.sec_per_step}s/步)
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Card 3: Manual Faults & Timing */}
            <div
              style={{
                background: 'rgba(15, 21, 33, 0.88)',
                border: '1px solid rgba(245, 158, 11, 0.26)',
                borderRadius: 12,
                padding: '12px 14px',
                display: 'flex',
                flexDirection: 'column',
                gap: 6,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5, fontWeight: 700, color: '#fde68a' }}>
                <Clock size={15} />
                2 组手动微调错误姿势 + 批量耗时汇总
              </div>
              <div style={{ fontSize: 11.5, color: '#cbd5e1', lineHeight: 1.5 }}>
                • <strong style={{ color: '#fde68a' }}>手动错姿1：动态膝盖内扣</strong>（`kneeValgusDeg=22°`）<br />
                • <strong style={{ color: '#fde68a' }}>手动错姿2：早安式前倾圆背</strong>（`trunkLean=22°, lumbar=18°`）<br />
                • 实测单条耗时：<strong style={{ color: '#6ee7b7' }}>{v2TimingStats.min}s–{v2TimingStats.max}s</strong>（均值 {v2TimingStats.avg}s，约 4.7 分钟/条），侧身也可自动从正面照转至 90°。
              </div>
            </div>
          </div>
        ) : (
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
              gap: 12,
            }}
          >
            <div
              style={{
                background: 'rgba(15, 21, 33, 0.88)',
                border: '1px solid rgba(56, 189, 248, 0.24)',
                borderRadius: 12,
                padding: '12px 14px',
              }}
            >
              <div style={{ fontSize: 12.5, fontWeight: 700, color: '#7dd3fc', marginBottom: 4 }}>V1：16 段纯文本提示词生成</div>
              <div style={{ fontSize: 12, color: '#cbd5e1', lineHeight: 1.5 }}>
                未传入真人照片，仅依赖文字描摹运动员外貌与健身房环境，768×1024 · 50 步下耗时 569s–1303s/条。
              </div>
            </div>
            <div
              style={{
                background: 'rgba(15, 21, 33, 0.88)',
                border: '1px solid rgba(245, 158, 11, 0.24)',
                borderRadius: 12,
                padding: '12px 14px',
              }}
            >
              <div style={{ fontSize: 12.5, fontWeight: 700, color: '#fde68a', marginBottom: 4 }}>V1：UI-PRMD 实采错误深蹲迁移</div>
              <div style={{ fontSize: 12, color: '#cbd5e1', lineHeight: 1.5 }}>
                复现 UI-PRMD `m01_s03_e02_inc` 双臂上举平衡代偿与躯干前倾动作。
              </div>
            </div>
          </div>
        )}

        {/* Sticky controls toolbar */}
        <div
          style={{
            position: 'sticky',
            top: 0,
            zIndex: 15,
            background: 'rgba(12, 17, 27, 0.94)',
            backdropFilter: 'blur(10px)',
            border: '1px solid rgba(148, 163, 184, 0.18)',
            borderRadius: 12,
            padding: '10px 14px',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
          }}
        >
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6 }}>
            <button type="button" style={pillButtonStyle(displayMode === 'pk', 'cyan')} onClick={() => setDisplayMode('pk')}>
              <Eye size={13} />
              方案1 vs 方案3 直接PK（每行4片）
            </button>
            <button
              type="button"
              style={pillButtonStyle(displayMode === 'by-driver', 'emerald')}
              onClick={() => setDisplayMode('by-driver')}
            >
              <Film size={13} />
              驱动 → 白人/黑人展开（每行3片）
            </button>
            <button type="button" style={pillButtonStyle(displayMode === 'grids', 'amber')} onClick={() => setDisplayMode('grids')}>
              <Grid size={13} />
              高清抽帧长图（{activeSheets.length}张）
            </button>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
            {displayMode !== 'grids' && (
              <>
                {experiment === 'v2' ? (
                  <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 4 }}>
                    <button
                      type="button"
                      style={pillButtonStyle(v2PostureFilter === 'all')}
                      onClick={() => setV2PostureFilter('all')}
                    >
                      全部姿态
                    </button>
                    <button
                      type="button"
                      style={pillButtonStyle(v2PostureFilter === 'standard', 'emerald')}
                      onClick={() => setV2PostureFilter('standard')}
                    >
                      标准深蹲
                    </button>
                    <button
                      type="button"
                      style={pillButtonStyle(v2PostureFilter === 'manual_valgus', 'amber')}
                      onClick={() => setV2PostureFilter('manual_valgus')}
                    >
                      动态膝盖内扣
                    </button>
                    <button
                      type="button"
                      style={pillButtonStyle(v2PostureFilter === 'manual_good_morning', 'amber')}
                      onClick={() => setV2PostureFilter('manual_good_morning')}
                    >
                      早安式前倾圆背
                    </button>
                  </div>
                ) : (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                    <button
                      type="button"
                      style={pillButtonStyle(v1PostureFilter === 'all')}
                      onClick={() => setV1PostureFilter('all')}
                    >
                      全部姿态
                    </button>
                    <button
                      type="button"
                      style={pillButtonStyle(v1PostureFilter === 'standard', 'emerald')}
                      onClick={() => setV1PostureFilter('standard')}
                    >
                      标准深蹲
                    </button>
                    <button
                      type="button"
                      style={pillButtonStyle(v1PostureFilter === 'fault', 'amber')}
                      onClick={() => setV1PostureFilter('fault')}
                    >
                      UI-PRMD 错误深蹲
                    </button>
                  </div>
                )}

                <div style={{ width: 1, height: 18, background: 'rgba(148, 163, 184, 0.2)' }} />

                <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                  <button type="button" style={pillButtonStyle(viewFilter === 'all')} onClick={() => setViewFilter('all')}>
                    正+侧
                  </button>
                  <button type="button" style={pillButtonStyle(viewFilter === 'front')} onClick={() => setViewFilter('front')}>
                    仅正面
                  </button>
                  <button type="button" style={pillButtonStyle(viewFilter === 'side')} onClick={() => setViewFilter('side')}>
                    仅侧面
                  </button>
                </div>

                {displayMode === 'pk' && (
                  <>
                    <div style={{ width: 1, height: 18, background: 'rgba(148, 163, 184, 0.2)' }} />
                    <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                      <button type="button" style={pillButtonStyle(athleteFilter === 'all')} onClick={() => setAthleteFilter('all')}>
                        双人种
                      </button>
                      <button
                        type="button"
                        style={pillButtonStyle(athleteFilter === 'white')}
                        onClick={() => setAthleteFilter('white')}
                      >
                        仅白人
                      </button>
                      <button
                        type="button"
                        style={pillButtonStyle(athleteFilter === 'black')}
                        onClick={() => setAthleteFilter('black')}
                      >
                        仅黑人
                      </button>
                    </div>
                  </>
                )}

                <div style={{ width: 1, height: 18, background: 'rgba(148, 163, 184, 0.2)' }} />

                <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                  <button type="button" style={pillButtonStyle(isPlayingAll, 'emerald')} onClick={handleTogglePlayAll}>
                    {isPlayingAll ? <Pause size={13} /> : <Play size={13} />}
                    {isPlayingAll ? '全部暂停' : '全部播放'}
                  </button>
                  <button type="button" style={pillButtonStyle(false)} onClick={handleRestartSync}>
                    <RotateCcw size={13} />
                    归零同步
                  </button>
                  <button
                    type="button"
                    style={pillButtonStyle(playbackRate === 0.5, 'amber')}
                    onClick={() => handleRateChange(playbackRate === 0.5 ? 1 : 0.5)}
                  >
                    {playbackRate === 0.5 ? '0.5× 慢放中' : '0.5× 慢放对比'}
                  </button>
                </div>
              </>
            )}
          </div>
        </div>

        {/* Content body */}
        {displayMode !== 'grids' ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            {rowsToRender.map((row) => (
              <section
                key={row.key}
                style={{
                  background: 'rgba(15, 21, 33, 0.72)',
                  border:
                    row.tone === 'fault'
                      ? '1px solid rgba(245, 158, 11, 0.24)'
                      : '1px solid rgba(148, 163, 184, 0.16)',
                  borderRadius: 14,
                  padding: '13px 15px 15px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 11,
                }}
              >
                <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <div>
                    <div style={{ fontSize: 14, fontWeight: 700, color: '#f8fafc' }}>{row.heading}</div>
                    <div style={{ fontSize: 11.5, color: '#94a3b8', marginTop: 2 }}>{row.subheading}</div>
                  </div>
                  <span
                    style={{
                      fontSize: 11,
                      padding: '3px 9px',
                      borderRadius: 999,
                      background: 'rgba(24, 33, 50, 0.9)',
                      border: '1px solid rgba(148, 163, 184, 0.22)',
                      color: '#cbd5e1',
                    }}
                  >
                    {row.badge}
                  </span>
                </div>

                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns:
                      displayMode === 'pk'
                        ? 'repeat(auto-fit, minmax(220px, 1fr))'
                        : 'repeat(auto-fit, minmax(260px, 1fr))',
                    gap: 12,
                  }}
                >
                  {row.tiles.map((tile) => (
                    <VideoCard
                      key={tile.id}
                      tile={tile}
                      playbackRate={playbackRate}
                      unmutedId={unmutedId}
                      onToggleMute={handleToggleMute}
                      onOpenLightbox={openVideoLightbox}
                      registerVideoRef={registerVideoRef}
                    />
                  ))}
                </div>
              </section>
            ))}
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              {activeSheets.map((sheet) => (
                <button
                  key={sheet.id}
                  type="button"
                  style={pillButtonStyle(activeGrid.id === sheet.id, 'amber')}
                  onClick={() => setActiveGridId(sheet.id)}
                >
                  <Sparkles size={12} />
                  {sheet.title.split('（')[0]}
                </button>
              ))}
            </div>

            <div
              style={{
                background: 'rgba(15, 21, 33, 0.85)',
                border: '1px solid rgba(148, 163, 184, 0.18)',
                borderRadius: 14,
                padding: 16,
                display: 'flex',
                flexDirection: 'column',
                gap: 12,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
                <div>
                  <div style={{ fontSize: 15, fontWeight: 700, color: '#f8fafc' }}>{activeGrid.title}</div>
                  <div style={{ fontSize: 12, color: '#94a3b8', marginTop: 2 }}>{activeGrid.subtitle}</div>
                </div>
                <button
                  type="button"
                  style={pillButtonStyle(false)}
                  onClick={() =>
                    setLightbox({
                      title: activeGrid.title,
                      subtitle: activeGrid.subtitle,
                      kind: 'image',
                      src: activeGrid.src,
                    })
                  }
                >
                  <Maximize2 size={13} />
                  全屏看大图
                </button>
              </div>

              <img
                src={activeGrid.src}
                alt={activeGrid.title}
                onClick={() =>
                  setLightbox({
                    title: activeGrid.title,
                    subtitle: activeGrid.subtitle,
                    kind: 'image',
                    src: activeGrid.src,
                  })
                }
                style={{
                  width: '100%',
                  height: 'auto',
                  borderRadius: 10,
                  border: '1px solid rgba(148, 163, 184, 0.16)',
                  cursor: 'zoom-in',
                  display: 'block',
                }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Lightbox modal */}
      {lightbox && (
        <div
          onClick={() => setLightbox(null)}
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 80,
            background: 'rgba(3, 6, 12, 0.88)',
            backdropFilter: 'blur(8px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 24,
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              maxWidth: lightbox.kind === 'image' ? '92vw' : 560,
              width: '100%',
              maxHeight: '92vh',
              background: '#0f172a',
              border: '1px solid rgba(148, 163, 184, 0.25)',
              borderRadius: 14,
              overflow: 'hidden',
              display: 'flex',
              flexDirection: 'column',
            }}
          >
            <div
              style={{
                padding: '12px 16px',
                borderBottom: '1px solid rgba(148, 163, 184, 0.16)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
              }}
            >
              <div style={{ minWidth: 0 }}>
                <div style={{ fontSize: 14, fontWeight: 700, color: '#f8fafc' }}>{lightbox.title}</div>
                <div style={{ fontSize: 11.5, color: '#94a3b8', marginTop: 2 }}>{lightbox.subtitle}</div>
              </div>
              <button
                type="button"
                onClick={() => setLightbox(null)}
                style={{
                  border: '1px solid rgba(148, 163, 184, 0.28)',
                  background: 'rgba(30, 41, 59, 0.8)',
                  color: '#f8fafc',
                  borderRadius: 8,
                  width: 32,
                  height: 32,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  cursor: 'pointer',
                  flexShrink: 0,
                }}
              >
                <X size={16} />
              </button>
            </div>

            <div style={{ padding: 14, overflow: 'auto', display: 'flex', flexDirection: 'column', gap: 10 }}>
              {lightbox.kind === 'video' ? (
                <video
                  src={lightbox.src}
                  controls
                  autoPlay
                  loop
                  playsInline
                  style={{
                    width: '100%',
                    maxHeight: '72vh',
                    borderRadius: 10,
                    background: '#05080f',
                  }}
                />
              ) : (
                <img
                  src={lightbox.src}
                  alt={lightbox.title}
                  style={{
                    width: '100%',
                    height: 'auto',
                    borderRadius: 8,
                    display: 'block',
                  }}
                />
              )}
              {lightbox.detailNote && (
                <div style={{ fontSize: 12, color: '#cbd5e1', lineHeight: 1.55, whiteSpace: 'pre-line' }}>
                  {lightbox.detailNote}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
