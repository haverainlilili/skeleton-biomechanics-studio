import React from 'react';
import {
  Activity,
  Camera,
  Dumbbell,
  Eye,
  Grid,
  Route,
  Sparkles,
  Square,
  Target,
  Video,
} from 'lucide-react';
import { CameraPreset, EquipmentType, ExercisePreset, VisualOptions } from '../types/skeleton';

interface TopBarProps {
  activeExercise: ExercisePreset;
  visuals: VisualOptions;
  onUpdateVisuals: (patch: Partial<VisualOptions>) => void;
  onCameraPreset: (preset: CameraPreset) => void;
  isRecording: boolean;
  recordingSec: number;
  onOpenExport: () => void;
  onStopRecording: () => void;
  studioMode?: 'compare' | 'realtime' | 'h3' | 'legacy';
  onChangeStudioMode?: (mode: 'compare' | 'realtime' | 'h3' | 'legacy') => void;
}

const CAMERA_OPTIONS: { id: CameraPreset; label: string }[] = [
  { id: 'threeQuarter', label: '45°透视' },
  { id: 'front', label: '正面' },
  { id: 'side', label: '侧面' },
  { id: 'back', label: '背面' },
  { id: 'top', label: '俯视' },
];

const EQUIPMENT_OPTIONS: { id: EquipmentType; label: string }[] = [
  { id: 'none', label: '徒手' },
  { id: 'dumbbells', label: '哑铃' },
  { id: 'barbell', label: '杠铃' },
];

export const TopBar: React.FC<TopBarProps> = ({
  activeExercise,
  visuals,
  onUpdateVisuals,
  onCameraPreset,
  isRecording,
  recordingSec,
  onOpenExport,
  onStopRecording,
  studioMode = 'legacy',
  onChangeStudioMode,
}) => {
  const formatTime = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  };

  return (
    <header
      style={{
        height: 54,
        background: 'rgba(12, 17, 27, 0.96)',
        borderBottom: '1px solid var(--border-subtle)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '0 14px',
        gap: 12,
        flexShrink: 0,
        zIndex: 20,
      }}
    >
      {/* Brand + Active Exercise Badge */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0, flexShrink: 1 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
          <div
            style={{
              width: 28,
              height: 28,
              borderRadius: 8,
              background: 'linear-gradient(135deg, #0ea5e9, #2563eb)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 0 14px rgba(14, 165, 233, 0.45)',
            }}
          >
            <Activity size={16} color="#fff" />
          </div>
          <div style={{ whiteSpace: 'nowrap' }}>
            <div style={{ fontSize: 13.5, fontWeight: 700, letterSpacing: '0.02em', lineHeight: 1.1 }}>
              OsteoFit 3D
            </div>
            <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>写实骨骼动作台</div>
          </div>
        </div>

        <div style={{ width: 1, height: 22, background: 'var(--border-subtle)', flexShrink: 0 }} />

        {onChangeStudioMode && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 2,
              background: 'rgba(24, 33, 50, 0.85)',
              padding: 2,
              borderRadius: 7,
              border: '1px solid var(--border-subtle)',
              flexShrink: 0,
            }}
          >
            <button
              onClick={() => onChangeStudioMode('compare')}
              style={{
                border: 'none',
                padding: '4px 8px',
                borderRadius: 5,
                fontSize: 11,
                fontWeight: studioMode === 'compare' ? 600 : 400,
                background: studioMode === 'compare' ? 'rgba(56, 189, 248, 0.22)' : 'transparent',
                color: studioMode === 'compare' ? '#7dd3fc' : '#94a3b8',
                cursor: 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              方案1 vs 方案3 对比
            </button>
            <button
              onClick={() => onChangeStudioMode('h3')}
              style={{
                border: 'none',
                padding: '4px 8px',
                borderRadius: 5,
                fontSize: 11,
                fontWeight: studioMode === 'h3' ? 600 : 500,
                background: studioMode === 'h3' ? 'rgba(16, 185, 129, 0.22)' : 'transparent',
                color: studioMode === 'h3' ? '#6ee7b7' : '#cbd5e1',
                cursor: 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              H3 实拍视频对比 (V2 · 24段)
            </button>
            <button
              onClick={() => onChangeStudioMode('legacy')}
              style={{
                border: 'none',
                padding: '4px 8px',
                borderRadius: 5,
                fontSize: 11,
                fontWeight: studioMode === 'legacy' ? 600 : 400,
                background: studioMode === 'legacy' ? 'rgba(56, 189, 248, 0.22)' : 'transparent',
                color: studioMode === 'legacy' ? '#7dd3fc' : '#94a3b8',
                cursor: 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              原 CT 242骨工作台
            </button>
          </div>
        )}

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0, overflow: 'hidden' }}>
          <span
            style={{
              fontSize: 12.5,
              fontWeight: 600,
              color: 'var(--text-primary)',
              whiteSpace: 'nowrap',
              flexShrink: 0,
            }}
          >
            {activeExercise.name}
          </span>
          <div style={{ display: 'flex', gap: 4, overflow: 'hidden', minWidth: 0 }}>
            {activeExercise.targetMuscles.slice(0, 2).map((m) => (
              <span
                key={m}
                style={{
                  fontSize: 10,
                  padding: '2px 6px',
                  borderRadius: 999,
                  background: 'rgba(239, 68, 68, 0.14)',
                  border: '1px solid rgba(239, 68, 68, 0.3)',
                  color: '#fca5a5',
                  whiteSpace: 'nowrap',
                }}
              >
                {m}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Center Controls: Camera + Visual Overlays + Equipment */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 7, flexShrink: 0 }}>
        {/* Camera Presets */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 1,
            background: 'rgba(24, 33, 50, 0.75)',
            padding: 3,
            borderRadius: 8,
            border: '1px solid var(--border-subtle)',
            flexShrink: 0,
          }}
        >
          <Camera size={12} color="#94a3b8" style={{ margin: '0 4px', flexShrink: 0 }} />
          {CAMERA_OPTIONS.map((cam) => (
            <button
              key={cam.id}
              onClick={() => onCameraPreset(cam.id)}
              style={{
                background: 'transparent',
                border: 'none',
                color: '#cbd5e1',
                fontSize: 11,
                padding: '4px 6px',
                borderRadius: 5,
                cursor: 'pointer',
                whiteSpace: 'nowrap',
              }}
              onMouseEnter={(e) => (e.currentTarget.style.background = 'rgba(56, 189, 248, 0.15)')}
              onMouseLeave={(e) => (e.currentTarget.style.background = 'transparent')}
              title={`切换至${cam.label}视角`}
            >
              {cam.label}
            </button>
          ))}
        </div>

        {/* Visual Aid Toggles */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 2,
            background: 'rgba(24, 33, 50, 0.75)',
            padding: 3,
            borderRadius: 8,
            border: '1px solid var(--border-subtle)',
            flexShrink: 0,
          }}
        >
          <ToggleChip
            active={visuals.showAngles}
            onClick={() => onUpdateVisuals({ showAngles: !visuals.showAngles })}
            icon={<Eye size={12} />}
            label="角度"
          />
          <ToggleChip
            active={visuals.showTrail}
            onClick={() => onUpdateVisuals({ showTrail: !visuals.showTrail })}
            icon={<Route size={12} />}
            label="轨迹"
          />
          <ToggleChip
            active={visuals.showCoM}
            onClick={() => onUpdateVisuals({ showCoM: !visuals.showCoM })}
            icon={<Target size={12} />}
            label="重心"
          />
          <ToggleChip
            active={visuals.showMuscles}
            onClick={() => onUpdateVisuals({ showMuscles: !visuals.showMuscles })}
            icon={<Sparkles size={12} />}
            label="肌群"
            accent="red"
          />
          <ToggleChip
            active={visuals.showGrid}
            onClick={() => onUpdateVisuals({ showGrid: !visuals.showGrid })}
            icon={<Grid size={12} />}
            label="网格"
          />
        </div>

        {/* Equipment Selector */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 1,
            background: 'rgba(24, 33, 50, 0.75)',
            padding: 3,
            borderRadius: 8,
            border: '1px solid var(--border-subtle)',
            flexShrink: 0,
          }}
        >
          <Dumbbell size={12} color="#94a3b8" style={{ margin: '0 4px', flexShrink: 0 }} />
          {EQUIPMENT_OPTIONS.map((eq) => {
            const active = visuals.equipment === eq.id;
            return (
              <button
                key={eq.id}
                onClick={() => onUpdateVisuals({ equipment: eq.id })}
                style={{
                  border: 'none',
                  fontSize: 11,
                  padding: '4px 6px',
                  borderRadius: 5,
                  cursor: 'pointer',
                  whiteSpace: 'nowrap',
                  background: active ? 'rgba(56, 189, 248, 0.22)' : 'transparent',
                  color: active ? '#7dd3fc' : '#94a3b8',
                  fontWeight: active ? 600 : 400,
                }}
              >
                {eq.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Video Export Button */}
      <div style={{ flexShrink: 0 }}>
        {isRecording ? (
          <button
            onClick={onStopRecording}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              background: 'rgba(239, 68, 68, 0.2)',
              border: '1px solid rgba(239, 68, 68, 0.65)',
              color: '#fecaca',
              padding: '6px 11px',
              borderRadius: 8,
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
              whiteSpace: 'nowrap',
            }}
          >
            <span
              className="rec-dot"
              style={{ width: 8, height: 8, borderRadius: '50%', background: '#ef4444', display: 'inline-block' }}
            />
            <Square size={12} fill="currentColor" />
            <span>停止 {formatTime(recordingSec)}</span>
          </button>
        ) : (
          <button
            onClick={onOpenExport}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              background: 'linear-gradient(135deg, #0284c7, #2563eb)',
              border: '1px solid rgba(56, 189, 248, 0.4)',
              color: '#ffffff',
              padding: '6px 11px',
              borderRadius: 8,
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
              whiteSpace: 'nowrap',
              boxShadow: '0 2px 12px rgba(14, 165, 233, 0.32)',
            }}
          >
            <Video size={14} />
            <span>导出视频</span>
          </button>
        )}
      </div>
    </header>
  );
};

interface ToggleChipProps {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  label: string;
  accent?: 'cyan' | 'red';
}

const ToggleChip: React.FC<ToggleChipProps> = ({ active, onClick, icon, label, accent = 'cyan' }) => {
  const activeBg = accent === 'red' ? 'rgba(239, 68, 68, 0.22)' : 'rgba(56, 189, 248, 0.2)';
  const activeColor = accent === 'red' ? '#fca5a5' : '#7dd3fc';
  return (
    <button
      onClick={onClick}
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 3,
        border: 'none',
        fontSize: 11,
        padding: '4px 6px',
        borderRadius: 5,
        cursor: 'pointer',
        whiteSpace: 'nowrap',
        background: active ? activeBg : 'transparent',
        color: active ? activeColor : '#94a3b8',
        fontWeight: active ? 600 : 400,
      }}
    >
      {icon}
      <span>{label}</span>
    </button>
  );
};
