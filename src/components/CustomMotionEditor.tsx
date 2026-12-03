import React, { useRef } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Camera,
  Copy,
  Download,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
} from 'lucide-react';
import { clonePose } from '../data/joints';
import { ExercisePreset, GroundMode, Keyframe, Pose } from '../types/skeleton';

interface CustomMotionEditorProps {
  customExercises: ExercisePreset[];
  activeExercise: ExercisePreset;
  currentPose: Pose;
  onSelectExercise: (ex: ExercisePreset) => void;
  onCreateNew: () => void;
  onUpdateCustom: (updated: ExercisePreset) => void;
  onDeleteCustom: (id: string) => void;
  onPreviewKeyframe: (kf: Keyframe, index: number) => void;
  onImportCustom: (ex: ExercisePreset) => void;
}

const GROUND_MODES: { value: GroundMode; label: string }[] = [
  { value: 'feet', label: '双脚接地' },
  { value: 'plank', label: '手脚支撑(俯卧)' },
  { value: 'free', label: '自由悬空' },
];

export const CustomMotionEditor: React.FC<CustomMotionEditorProps> = ({
  customExercises,
  activeExercise,
  currentPose,
  onSelectExercise,
  onCreateNew,
  onUpdateCustom,
  onDeleteCustom,
  onPreviewKeyframe,
  onImportCustom,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const isEditingCustom = Boolean(activeExercise.isCustom);

  const captureNewKeyframe = () => {
    if (!isEditingCustom) return;
    const nextIdx = activeExercise.keyframes.length + 1;
    const newKf: Keyframe = {
      id: `kf-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: `关键帧 ${nextIdx}`,
      duration: 0.9,
      pose: clonePose(currentPose),
    };
    onUpdateCustom({
      ...activeExercise,
      keyframes: [...activeExercise.keyframes, newKf],
    });
  };

  const overwriteKeyframe = (kfId: string) => {
    if (!isEditingCustom) return;
    onUpdateCustom({
      ...activeExercise,
      keyframes: activeExercise.keyframes.map((k) =>
        k.id === kfId ? { ...k, pose: clonePose(currentPose) } : k
      ),
    });
  };

  const moveKeyframe = (index: number, dir: -1 | 1) => {
    if (!isEditingCustom) return;
    const target = index + dir;
    if (target < 0 || target >= activeExercise.keyframes.length) return;
    const list = [...activeExercise.keyframes];
    const [item] = list.splice(index, 1);
    list.splice(target, 0, item);
    onUpdateCustom({ ...activeExercise, keyframes: list });
  };

  const duplicateKeyframe = (index: number) => {
    if (!isEditingCustom) return;
    const src = activeExercise.keyframes[index];
    const copy: Keyframe = {
      id: `kf-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: `${src.name} 副本`,
      duration: src.duration,
      pose: clonePose(src.pose),
    };
    const list = [...activeExercise.keyframes];
    list.splice(index + 1, 0, copy);
    onUpdateCustom({ ...activeExercise, keyframes: list });
  };

  const deleteKeyframe = (kfId: string) => {
    if (!isEditingCustom || activeExercise.keyframes.length <= 1) return;
    onUpdateCustom({
      ...activeExercise,
      keyframes: activeExercise.keyframes.filter((k) => k.id !== kfId),
    });
  };

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(activeExercise, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeExercise.name.replace(/\s+/g, '_')}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  };

  const handleImportJson = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as ExercisePreset;
      if (parsed && Array.isArray(parsed.keyframes) && parsed.keyframes.length > 0) {
        onImportCustom({
          ...parsed,
          id: `custom-${Date.now()}`,
          category: '自定义',
          isCustom: true,
        });
      }
    } catch {
      // Ignore malformed JSON silently
    } finally {
      e.target.value = '';
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Top Action Bar */}
      <div
        style={{
          padding: 10,
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          flexDirection: 'column',
          gap: 8,
        }}
      >
        <div style={{ display: 'flex', gap: 6 }}>
          <button
            onClick={onCreateNew}
            style={{
              flex: 1,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 5,
              background: 'rgba(14, 165, 233, 0.2)',
              border: '1px solid var(--border-active)',
              color: '#7dd3fc',
              padding: '7px 10px',
              borderRadius: 7,
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            <Plus size={14} />
            <span>新建自定义动作</span>
          </button>

          <button
            onClick={() => fileInputRef.current?.click()}
            title="导入动作 JSON"
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: 'var(--bg-card)',
              border: '1px solid var(--border-subtle)',
              color: '#cbd5e1',
              padding: '7px 9px',
              borderRadius: 7,
              cursor: 'pointer',
            }}
          >
            <Upload size={14} />
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            onChange={handleImportJson}
            style={{ display: 'none' }}
          />
        </div>

        {/* Custom exercise switcher */}
        {customExercises.length > 0 && (
          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
            {customExercises.map((ce) => {
              const active = ce.id === activeExercise.id;
              return (
                <button
                  key={ce.id}
                  onClick={() => onSelectExercise(ce)}
                  style={{
                    fontSize: 11,
                    padding: '3px 8px',
                    borderRadius: 5,
                    cursor: 'pointer',
                    background: active ? 'rgba(245, 158, 11, 0.2)' : 'rgba(24, 33, 50, 0.7)',
                    border: active ? '1px solid rgba(245, 158, 11, 0.6)' : '1px solid var(--border-subtle)',
                    color: active ? '#fcd34d' : '#94a3b8',
                    fontWeight: active ? 600 : 400,
                  }}
                >
                  {ce.name}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Editor Body */}
      {!isEditingCustom ? (
        <div
          style={{
            flex: 1,
            padding: 18,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'center',
            alignItems: 'center',
            textAlign: 'center',
            gap: 10,
            color: 'var(--text-secondary)',
            fontSize: 12.5,
          }}
        >
          <div>当前选中的是系统预设动作「{activeExercise.name}」。</div>
          <div style={{ color: 'var(--text-muted)', fontSize: 11.5, lineHeight: 1.5 }}>
            点击上方「新建自定义动作」从零编排，或在「预设动作库」点击「克隆编辑」基于现有动作微调关键帧。
          </div>
        </div>
      ) : (
        <div style={{ flex: 1, overflowY: 'auto', padding: 10, display: 'flex', flexDirection: 'column', gap: 10 }}>
          {/* Name & Ground Mode */}
          <div
            style={{
              background: 'var(--bg-card)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 8,
              padding: 9,
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
            }}
          >
            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              <input
                type="text"
                value={activeExercise.name}
                onChange={(e) => onUpdateCustom({ ...activeExercise, name: e.target.value })}
                placeholder="输入动作名称"
                style={{
                  flex: 1,
                  background: 'rgba(9, 13, 20, 0.7)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 6,
                  padding: '5px 8px',
                  color: '#f1f5f9',
                  fontSize: 12.5,
                  fontWeight: 600,
                }}
              />
              <button
                onClick={handleExportJson}
                title="导出此动作 JSON"
                style={iconBtnStyle}
              >
                <Download size={13} />
              </button>
              <button
                onClick={() => onDeleteCustom(activeExercise.id)}
                title="删除此自定义动作"
                style={{ ...iconBtnStyle, color: '#fca5a5' }}
              >
                <Trash2 size={13} />
              </button>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
              <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>接地模式</span>
              <select
                value={activeExercise.groundMode}
                onChange={(e) =>
                  onUpdateCustom({ ...activeExercise, groundMode: e.target.value as GroundMode })
                }
                style={{
                  background: 'rgba(9, 13, 20, 0.85)',
                  border: '1px solid var(--border-subtle)',
                  color: '#e2e8f0',
                  fontSize: 11.5,
                  borderRadius: 5,
                  padding: '3px 7px',
                }}
              >
                {GROUND_MODES.map((gm) => (
                  <option key={gm.value} value={gm.value}>
                    {gm.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Capture Current Pose CTA */}
          <button
            onClick={captureNewKeyframe}
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 6,
              background: 'linear-gradient(135deg, #f59e0b, #d97706)',
              border: 'none',
              color: '#0f172a',
              fontWeight: 700,
              fontSize: 12.5,
              padding: '8px 12px',
              borderRadius: 8,
              cursor: 'pointer',
              boxShadow: '0 2px 12px rgba(245, 158, 11, 0.28)',
            }}
          >
            <Camera size={14} />
            <span>捕捉当前姿态为关键帧</span>
          </button>

          {/* Keyframe List */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
            {activeExercise.keyframes.map((kf, idx) => (
              <div
                key={kf.id}
                onClick={() => onPreviewKeyframe(kf, idx)}
                style={{
                  background: 'var(--bg-card)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 8,
                  padding: '8px 9px',
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span
                    style={{
                      fontSize: 10.5,
                      fontWeight: 700,
                      color: '#38bdf8',
                      background: 'rgba(56, 189, 248, 0.14)',
                      padding: '1px 6px',
                      borderRadius: 4,
                    }}
                  >
                    #{idx + 1}
                  </span>
                  <input
                    type="text"
                    value={kf.name}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => {
                      const val = e.target.value;
                      onUpdateCustom({
                        ...activeExercise,
                        keyframes: activeExercise.keyframes.map((item) =>
                          item.id === kf.id ? { ...item, name: val } : item
                        ),
                      });
                    }}
                    style={{
                      flex: 1,
                      minWidth: 0,
                      background: 'transparent',
                      border: 'none',
                      borderBottom: '1px solid rgba(148,163,184,0.2)',
                      color: '#f1f5f9',
                      fontSize: 12,
                      padding: '2px 0',
                      outline: 'none',
                    }}
                  />

                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      overwriteKeyframe(kf.id);
                    }}
                    title="用当前右侧调好的姿态覆盖此帧"
                    style={iconBtnStyle}
                  >
                    <RefreshCw size={11} />
                  </button>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      moveKeyframe(idx, -1);
                    }}
                    disabled={idx === 0}
                    title="上移"
                    style={iconBtnStyle}
                  >
                    <ArrowUp size={11} />
                  </button>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      moveKeyframe(idx, 1);
                    }}
                    disabled={idx === activeExercise.keyframes.length - 1}
                    title="下移"
                    style={iconBtnStyle}
                  >
                    <ArrowDown size={11} />
                  </button>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      duplicateKeyframe(idx);
                    }}
                    title="复制帧"
                    style={iconBtnStyle}
                  >
                    <Copy size={11} />
                  </button>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      deleteKeyframe(kf.id);
                    }}
                    disabled={activeExercise.keyframes.length <= 1}
                    title="删除帧"
                    style={{ ...iconBtnStyle, color: activeExercise.keyframes.length > 1 ? '#fca5a5' : '#475569' }}
                  >
                    <Trash2 size={11} />
                  </button>
                </div>

                <div
                  style={{ display: 'flex', alignItems: 'center', gap: 8 }}
                  onClick={(e) => e.stopPropagation()}
                >
                  <span style={{ fontSize: 10.5, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                    过渡时长
                  </span>
                  <input
                    type="range"
                    className="studio-slider amber"
                    min={0.2}
                    max={3.0}
                    step={0.05}
                    value={kf.duration}
                    onChange={(e) => {
                      const d = parseFloat(e.target.value);
                      onUpdateCustom({
                        ...activeExercise,
                        keyframes: activeExercise.keyframes.map((item) =>
                          item.id === kf.id ? { ...item, duration: d } : item
                        ),
                      });
                    }}
                  />
                  <span style={{ fontSize: 11, color: '#fcd34d', width: 34, textAlign: 'right' }}>
                    {kf.duration.toFixed(2)}s
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

const iconBtnStyle: React.CSSProperties = {
  background: 'rgba(15, 23, 42, 0.65)',
  border: '1px solid var(--border-subtle)',
  color: '#cbd5e1',
  width: 22,
  height: 22,
  borderRadius: 4,
  display: 'inline-flex',
  alignItems: 'center',
  justifyContent: 'center',
  cursor: 'pointer',
  padding: 0,
};
