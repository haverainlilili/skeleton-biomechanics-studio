import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Link2,
  Link2Off,
  Minus,
  Plus,
  RotateCcw,
  Sliders,
  Sparkles,
  X,
} from 'lucide-react';
import {
  hasActiveModifiers,
  hasActiveOffsets,
  JOINT_META,
  JOINT_META_MAP,
} from '../data/joints';
import {
  AxisKey,
  BiomechanicsTelemetry,
  ExercisePreset,
  FaultPreset,
  JointId,
  Pose,
  PostureModifiers,
} from '../types/skeleton';

interface JointControlsPanelProps {
  activeExercise: ExercisePreset;
  pose: Pose;
  jointOffsets: Pose;
  modifiers: PostureModifiers;
  telemetry: BiomechanicsTelemetry;
  selectedJoint: JointId | null;
  symmetry: boolean;
  jointEditMode: 'overlay' | 'freeze';
  onChangeJointEditMode: (mode: 'overlay' | 'freeze') => void;
  onToggleSymmetry: () => void;
  onChangeModifier: (key: keyof PostureModifiers, value: number) => void;
  onApplyFaultPreset: (preset: FaultPreset) => void;
  onResetModifiers: () => void;
  onChangeAngle: (jointId: JointId, axis: AxisKey, value: number) => void;
  onResetPoseOrOffsets: () => void;
  onSelectJoint: (id: JointId | null) => void;
}

type PartFilter = 'all' | 'head' | 'spine' | 'shoulder' | 'elbow' | 'wrist' | 'hip' | 'knee' | 'ankle';

const PART_FILTERS: { id: PartFilter; label: string; joints: JointId[] | null }[] = [
  { id: 'all', label: '全部', joints: null },
  { id: 'head', label: '头颈', joints: ['neck'] },
  { id: 'spine', label: '脊柱', joints: ['hips', 'spineLower', 'spineUpper'] },
  { id: 'shoulder', label: '肩', joints: ['shoulderL', 'shoulderR'] },
  { id: 'elbow', label: '肘', joints: ['elbowL', 'elbowR'] },
  { id: 'wrist', label: '腕', joints: ['wristL', 'wristR'] },
  { id: 'hip', label: '髋', joints: ['hipL', 'hipR'] },
  { id: 'knee', label: '膝', joints: ['kneeL', 'kneeR'] },
  { id: 'ankle', label: '踝', joints: ['ankleL', 'ankleR'] },
];

interface ModifierSliderMeta {
  key: keyof PostureModifiers;
  label: string;
  min: number;
  max: number;
  negLabel: string;
  posLabel: string;
}

const MODIFIER_SLIDERS: ModifierSliderMeta[] = [
  { key: 'spineCurveDeg', label: '脊柱形态', min: -25, max: 35, negLabel: '反弓塌腰', posLabel: '圆背弓腰' },
  { key: 'kneeValgusDeg', label: '膝盖力线', min: -30, max: 25, negLabel: '膝盖内扣', posLabel: '膝盖外撇' },
  { key: 'trunkLeanOffsetDeg', label: '躯干倾角', min: -20, max: 30, negLabel: '后仰/提臀', posLabel: '过度前倾' },
  { key: 'elbowFlareDeg', label: '手肘外展', min: -25, max: 45, negLabel: '过度夹肘', posLabel: '90°外翻' },
  { key: 'heelLiftDeg', label: '足跟抬起', min: 0, max: 28, negLabel: '全掌锁地', posLabel: '踮脚离地' },
  { key: 'asymmetryDeg', label: '左右偏斜', min: -18, max: 18, negLabel: '重心偏左', posLabel: '重心偏右' },
  { key: 'neckPitchOffsetDeg', label: '头颈俯仰', min: -30, max: 30, negLabel: '仰头折颈', posLabel: '低头探颈' },
];

export const JointControlsPanel: React.FC<JointControlsPanelProps> = ({
  activeExercise,
  pose,
  jointOffsets,
  modifiers,
  telemetry,
  selectedJoint,
  symmetry,
  jointEditMode,
  onChangeJointEditMode,
  onToggleSymmetry,
  onChangeModifier,
  onApplyFaultPreset,
  onResetModifiers,
  onChangeAngle,
  onResetPoseOrOffsets,
  onSelectJoint,
}) => {
  const [tab, setTab] = useState<'posture' | 'joints'>('posture');
  const [partFilter, setPartFilter] = useState<PartFilter>('all');
  const jointCardRefs = useRef<Partial<Record<JointId, HTMLDivElement | null>>>({});

  const isOverlay = jointEditMode === 'overlay' && Boolean(activeExercise.motionRef);
  const displayPose = isOverlay ? jointOffsets : pose;
  const modifiersDirty = hasActiveModifiers(modifiers);
  const offsetsDirty = hasActiveOffsets(jointOffsets);

  // When clicking a bone in 3D while in Joints tab, scroll straight to it
  useEffect(() => {
    if (!selectedJoint) return;
    if (tab === 'joints') {
      setPartFilter('all');
      requestAnimationFrame(() => {
        jointCardRefs.current[selectedJoint]?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      });
    }
  }, [selectedJoint, tab]);

  const filteredJoints = useMemo(() => {
    const spec = PART_FILTERS.find((f) => f.id === partFilter);
    if (!spec?.joints) return JOINT_META;
    const set = new Set(spec.joints);
    return JOINT_META.filter((j) => set.has(j.id));
  }, [partFilter]);

  const activePresetId = useMemo(() => {
    const presets = activeExercise.faultPresets;
    if (!presets || presets.length === 0) return null;
    for (const p of presets) {
      const match = MODIFIER_SLIDERS.every((s) => {
        const expected = p.modifiers[s.key] ?? 0;
        return Math.abs(modifiers[s.key] - expected) < 0.6;
      });
      if (match) return p.id;
    }
    return null;
  }, [activeExercise.faultPresets, modifiers]);

  const selectedFaultDesc = useMemo(() => {
    if (!activePresetId || !activeExercise.faultPresets) return null;
    return activeExercise.faultPresets.find((p) => p.id === activePresetId)?.description ?? null;
  }, [activePresetId, activeExercise.faultPresets]);

  return (
    <aside
      style={{
        width: 332,
        background: 'var(--bg-panel)',
        borderLeft: '1px solid var(--border-subtle)',
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        flexShrink: 0,
      }}
    >
      {/* Top 2-Tab Switcher */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: '1fr 1fr',
          padding: 6,
          gap: 6,
          borderBottom: '1px solid var(--border-subtle)',
          flexShrink: 0,
        }}
      >
        <button
          onClick={() => setTab('posture')}
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 5,
            padding: '7px 8px',
            borderRadius: 7,
            fontSize: 12,
            fontWeight: 600,
            cursor: 'pointer',
            border: tab === 'posture' ? '1px solid rgba(245, 158, 11, 0.55)' : '1px solid transparent',
            background: tab === 'posture' ? 'rgba(245, 158, 11, 0.16)' : 'transparent',
            color: tab === 'posture' ? '#fcd34d' : '#94a3b8',
          }}
        >
          <Sparkles size={13} />
          <span>姿势与错误调节</span>
        </button>

        <button
          onClick={() => setTab('joints')}
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 5,
            padding: '7px 8px',
            borderRadius: 7,
            fontSize: 12,
            fontWeight: 600,
            cursor: 'pointer',
            border: tab === 'joints' ? '1px solid var(--border-active)' : '1px solid transparent',
            background: tab === 'joints' ? 'rgba(14, 165, 233, 0.16)' : 'transparent',
            color: tab === 'joints' ? '#7dd3fc' : '#94a3b8',
          }}
        >
          <Sliders size={13} />
          <span>单关节精调</span>
        </button>
      </div>

      {tab === 'posture' ? (
        <div style={{ flex: 1, overflowY: 'auto', padding: 10, display: 'flex', flexDirection: 'column', gap: 10 }}>
          {/* Live Diagnostics Banner */}
          <div
            style={{
              background: 'rgba(15, 23, 42, 0.72)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 9,
              padding: '8px 10px',
              display: 'flex',
              flexDirection: 'column',
              gap: 6,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-secondary)' }}>
                实时生物力学诊断
              </span>
              {modifiersDirty && (
                <button
                  onClick={onResetModifiers}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 4,
                    background: 'rgba(16, 185, 129, 0.16)',
                    border: '1px solid rgba(16, 185, 129, 0.45)',
                    color: '#6ee7b7',
                    fontSize: 10.5,
                    fontWeight: 600,
                    padding: '2px 7px',
                    borderRadius: 5,
                    cursor: 'pointer',
                  }}
                >
                  <RotateCcw size={10} />
                  <span>恢复标准姿势</span>
                </button>
              )}
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
              {telemetry.diagnostics.map((d, idx) => {
                const bg =
                  d.level === 'danger'
                    ? 'rgba(239, 68, 68, 0.18)'
                    : d.level === 'warn'
                    ? 'rgba(245, 158, 11, 0.16)'
                    : 'rgba(16, 185, 129, 0.15)';
                const bd =
                  d.level === 'danger'
                    ? 'rgba(239, 68, 68, 0.5)'
                    : d.level === 'warn'
                    ? 'rgba(245, 158, 11, 0.45)'
                    : 'rgba(16, 185, 129, 0.4)';
                const col =
                  d.level === 'danger' ? '#fca5a5' : d.level === 'warn' ? '#fcd34d' : '#6ee7b7';
                return (
                  <span
                    key={idx}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 4,
                      fontSize: 11,
                      fontWeight: 600,
                      padding: '3px 7px',
                      borderRadius: 6,
                      background: bg,
                      border: `1px solid ${bd}`,
                      color: col,
                    }}
                  >
                    {d.level === 'good' ? <CheckCircle2 size={11} /> : <AlertTriangle size={11} />}
                    <span>{d.label}</span>
                  </span>
                );
              })}
            </div>
          </div>

          {/* One-Click Common Fault Presets */}
          {activeExercise.faultPresets && activeExercise.faultPresets.length > 0 && (
            <div
              style={{
                background: 'var(--bg-card)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 9,
                padding: '9px 10px',
                display: 'flex',
                flexDirection: 'column',
                gap: 7,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: 12, fontWeight: 700, color: '#f1f5f9' }}>
                  常见错误姿态一键切换
                </span>
                <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>播放中直接生效</span>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                {activeExercise.faultPresets.map((fp) => {
                  const isActive = activePresetId === fp.id;
                  const dotColor =
                    fp.severity === 'danger'
                      ? '#ef4444'
                      : fp.severity === 'warn'
                      ? '#f59e0b'
                      : '#10b981';
                  return (
                    <button
                      key={fp.id}
                      onClick={() => onApplyFaultPreset(fp)}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 5,
                        padding: '5px 8px',
                        borderRadius: 6,
                        fontSize: 11.5,
                        fontWeight: isActive ? 700 : 500,
                        cursor: 'pointer',
                        background: isActive
                          ? fp.severity === 'good'
                            ? 'rgba(16, 185, 129, 0.2)'
                            : 'rgba(245, 158, 11, 0.22)'
                          : 'rgba(15, 23, 42, 0.65)',
                        border: isActive
                          ? `1px solid ${dotColor}`
                          : '1px solid var(--border-subtle)',
                        color: isActive ? '#f8fafc' : '#cbd5e1',
                      }}
                    >
                      <span
                        style={{
                          width: 6,
                          height: 6,
                          borderRadius: '50%',
                          background: dotColor,
                          flexShrink: 0,
                        }}
                      />
                      <span>{fp.label}</span>
                    </button>
                  );
                })}
              </div>

              {selectedFaultDesc && (
                <div
                  style={{
                    fontSize: 11,
                    lineHeight: 1.45,
                    color: '#cbd5e1',
                    background: 'rgba(9, 13, 20, 0.5)',
                    padding: '6px 8px',
                    borderRadius: 6,
                  }}
                >
                  {selectedFaultDesc}
                </div>
              )}
            </div>
          )}

          {/* 7 Direct Biomechanical Sliders */}
          {!activeExercise.motionRef ? (
            <div
              style={{
                padding: 14,
                borderRadius: 8,
                background: 'var(--bg-card)',
                border: '1px solid var(--border-subtle)',
                fontSize: 12,
                color: 'var(--text-secondary)',
                lineHeight: 1.5,
              }}
            >
              当前为自定义关键帧动作，请切换至右侧「单关节精调」直接编辑各关节角度并更新关键帧。
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '0 2px' }}>
                <span style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--text-secondary)' }}>
                  自由组合姿态参数（实时动画叠加）
                </span>
                <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>点数值归零</span>
              </div>

              {MODIFIER_SLIDERS.map((m) => {
                const val = modifiers[m.key];
                const nonZero = Math.abs(val) > 0.5;
                return (
                  <div
                    key={m.key}
                    style={{
                      background: nonZero ? 'rgba(245, 158, 11, 0.09)' : 'var(--bg-card)',
                      border: nonZero
                        ? '1px solid rgba(245, 158, 11, 0.45)'
                        : '1px solid var(--border-subtle)',
                      borderRadius: 8,
                      padding: '7px 9px',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 4,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span style={{ fontSize: 12, fontWeight: 600, color: '#f1f5f9' }}>
                        {m.label}
                        <span style={{ fontSize: 10, color: 'var(--text-muted)', fontWeight: 400, marginLeft: 5 }}>
                          ({m.negLabel} / {m.posLabel})
                        </span>
                      </span>

                      <div style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
                        <button
                          onClick={() => onChangeModifier(m.key, Math.max(m.min, val - 5))}
                          style={nudgeBtnStyle}
                          title="-5°"
                        >
                          <Minus size={10} />
                        </button>
                        <button
                          onClick={() => onChangeModifier(m.key, 0)}
                          title="点击归零"
                          style={{
                            background: 'transparent',
                            border: 'none',
                            color: nonZero ? '#fcd34d' : '#94a3b8',
                            fontSize: 11.5,
                            fontWeight: 700,
                            fontVariantNumeric: 'tabular-nums',
                            width: 36,
                            textAlign: 'center',
                            cursor: 'pointer',
                            padding: 0,
                          }}
                        >
                          {val > 0 ? `+${Math.round(val)}°` : `${Math.round(val)}°`}
                        </button>
                        <button
                          onClick={() => onChangeModifier(m.key, Math.min(m.max, val + 5))}
                          style={nudgeBtnStyle}
                          title="+5°"
                        >
                          <Plus size={10} />
                        </button>
                      </div>
                    </div>

                    <input
                      type="range"
                      className="studio-slider amber"
                      min={m.min}
                      max={m.max}
                      step={1}
                      value={val}
                      onDoubleClick={() => onChangeModifier(m.key, 0)}
                      onChange={(e) => onChangeModifier(m.key, parseFloat(e.target.value))}
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>
      ) : (
        /* Tab 2: Direct Single-Joint Fine Tuning */
        <div style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
          {/* Mode + Symmetry + Quick Filter Bar */}
          <div
            style={{
              padding: '9px 10px',
              borderBottom: '1px solid var(--border-subtle)',
              display: 'flex',
              flexDirection: 'column',
              gap: 7,
              flexShrink: 0,
            }}
          >
            {activeExercise.motionRef && (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: '1fr 1fr',
                  gap: 5,
                  background: 'rgba(9, 13, 20, 0.65)',
                  padding: 3,
                  borderRadius: 7,
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <button
                  onClick={() => onChangeJointEditMode('overlay')}
                  style={{
                    border: 'none',
                    borderRadius: 5,
                    padding: '5px 6px',
                    fontSize: 11,
                    fontWeight: 600,
                    cursor: 'pointer',
                    background: jointEditMode === 'overlay' ? 'rgba(56, 189, 248, 0.22)' : 'transparent',
                    color: jointEditMode === 'overlay' ? '#7dd3fc' : '#94a3b8',
                  }}
                >
                  动态叠加 (播放生效)
                </button>
                <button
                  onClick={() => onChangeJointEditMode('freeze')}
                  style={{
                    border: 'none',
                    borderRadius: 5,
                    padding: '5px 6px',
                    fontSize: 11,
                    fontWeight: 600,
                    cursor: 'pointer',
                    background: jointEditMode === 'freeze' ? 'rgba(245, 158, 11, 0.22)' : 'transparent',
                    color: jointEditMode === 'freeze' ? '#fcd34d' : '#94a3b8',
                  }}
                >
                  定格摆姿 (手动FK)
                </button>
              </div>
            )}

            <div style={{ display: 'flex', gap: 6 }}>
              <button
                onClick={onToggleSymmetry}
                style={{
                  flex: 1,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: 5,
                  padding: '5px 8px',
                  borderRadius: 7,
                  fontSize: 11.5,
                  fontWeight: 600,
                  cursor: 'pointer',
                  background: symmetry ? 'rgba(16, 185, 129, 0.16)' : 'var(--bg-card)',
                  border: symmetry ? '1px solid rgba(16, 185, 129, 0.5)' : '1px solid var(--border-subtle)',
                  color: symmetry ? '#6ee7b7' : '#94a3b8',
                }}
              >
                {symmetry ? <Link2 size={13} /> : <Link2Off size={13} />}
                <span>{symmetry ? '左右对称联动: 开' : '左右独立调节'}</span>
              </button>

              <button
                onClick={onResetPoseOrOffsets}
                disabled={isOverlay && !offsetsDirty}
                title={isOverlay ? '清零所有单关节叠加偏移' : '重置为自然中立站姿'}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 4,
                  padding: '5px 9px',
                  borderRadius: 7,
                  fontSize: 11.5,
                  cursor: isOverlay && !offsetsDirty ? 'default' : 'pointer',
                  background: 'var(--bg-card)',
                  border: '1px solid var(--border-subtle)',
                  color: isOverlay && !offsetsDirty ? '#475569' : '#cbd5e1',
                }}
              >
                <RotateCcw size={12} />
                <span>{isOverlay ? '清零叠加' : '复位'}</span>
              </button>
            </div>

            {/* Body-part quick jump filter pills */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
              {PART_FILTERS.map((pf) => {
                const active = partFilter === pf.id;
                return (
                  <button
                    key={pf.id}
                    onClick={() => setPartFilter(pf.id)}
                    style={{
                      border: active ? '1px solid var(--border-active)' : '1px solid var(--border-subtle)',
                      background: active ? 'rgba(56, 189, 248, 0.18)' : 'rgba(15, 23, 42, 0.55)',
                      color: active ? '#7dd3fc' : '#94a3b8',
                      fontSize: 11,
                      padding: '3px 7px',
                      borderRadius: 5,
                      cursor: 'pointer',
                      fontWeight: active ? 600 : 400,
                    }}
                  >
                    {pf.label}
                  </button>
                );
              })}
            </div>

            {selectedJoint && (
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '4px 8px',
                  borderRadius: 6,
                  background: 'rgba(14, 165, 233, 0.16)',
                  border: '1px solid var(--border-active)',
                  fontSize: 11,
                  color: '#7dd3fc',
                }}
              >
                <span>已选中: {JOINT_META_MAP[selectedJoint].name}</span>
                <button
                  onClick={() => onSelectJoint(null)}
                  style={{
                    background: 'transparent',
                    border: 'none',
                    color: '#7dd3fc',
                    cursor: 'pointer',
                    display: 'flex',
                    padding: 2,
                  }}
                >
                  <X size={12} />
                </button>
              </div>
            )}
          </div>

          {/* Direct Filtered Joint Cards */}
          <div style={{ flex: 1, overflowY: 'auto', padding: 10, display: 'flex', flexDirection: 'column', gap: 8 }}>
            {filteredJoints.map((joint) => {
              const isSelected = joint.id === selectedJoint;
              return (
                <div
                  key={joint.id}
                  ref={(el) => {
                    jointCardRefs.current[joint.id] = el;
                  }}
                  onClick={() => onSelectJoint(joint.id)}
                  style={{
                    padding: '8px 9px',
                    borderRadius: 8,
                    background: isSelected ? 'rgba(14, 165, 233, 0.14)' : 'var(--bg-card)',
                    border: isSelected ? '1px solid var(--border-active)' : '1px solid var(--border-subtle)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 6,
                    flexShrink: 0,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span style={{ fontSize: 12, fontWeight: 600, color: isSelected ? '#7dd3fc' : '#f1f5f9' }}>
                      {joint.name}
                    </span>
                    <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                      {isOverlay ? '角度偏移 Δ°' : joint.enName}
                    </span>
                  </div>

                  {joint.axes.map((ax) => {
                    const minVal = isOverlay ? -60 : ax.min;
                    const maxVal = isOverlay ? 60 : ax.max;
                    const val = displayPose[joint.id][ax.key];
                    const nonZero = Math.abs(val) > 0.5;
                    return (
                      <div key={ax.key} style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11 }}>
                          <span style={{ color: 'var(--text-secondary)' }}>
                            {ax.label}{' '}
                            <span style={{ color: 'var(--text-muted)', fontSize: 10 }}>
                              ({ax.negLabel}/{ax.posLabel})
                            </span>
                          </span>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                onChangeAngle(joint.id, ax.key, Math.max(minVal, val - 5));
                              }}
                              style={nudgeBtnStyle}
                            >
                              <Minus size={10} />
                            </button>
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                onChangeAngle(joint.id, ax.key, 0);
                              }}
                              title="点击归零"
                              style={{
                                background: 'transparent',
                                border: 'none',
                                color: nonZero ? '#38bdf8' : '#94a3b8',
                                fontWeight: 700,
                                fontVariantNumeric: 'tabular-nums',
                                fontSize: 11,
                                width: 34,
                                textAlign: 'center',
                                cursor: 'pointer',
                                padding: 0,
                              }}
                            >
                              {isOverlay && val > 0 ? `+${Math.round(val)}°` : `${Math.round(val)}°`}
                            </button>
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                onChangeAngle(joint.id, ax.key, Math.min(maxVal, val + 5));
                              }}
                              style={nudgeBtnStyle}
                            >
                              <Plus size={10} />
                            </button>
                          </div>
                        </div>
                        <input
                          type="range"
                          className="studio-slider"
                          min={minVal}
                          max={maxVal}
                          step={1}
                          value={val}
                          onDoubleClick={() => onChangeAngle(joint.id, ax.key, 0)}
                          onChange={(e) => onChangeAngle(joint.id, ax.key, parseFloat(e.target.value))}
                        />
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </aside>
  );
};

const nudgeBtnStyle: React.CSSProperties = {
  width: 18,
  height: 18,
  borderRadius: 4,
  background: 'rgba(15, 23, 42, 0.7)',
  border: '1px solid var(--border-subtle)',
  color: '#cbd5e1',
  display: 'inline-flex',
  alignItems: 'center',
  justifyContent: 'center',
  cursor: 'pointer',
  padding: 0,
};
