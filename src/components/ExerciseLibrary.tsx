import React, { useMemo, useRef, useState } from 'react';
import { CopyPlus, Play, Search, Sparkles, Upload } from 'lucide-react';
import { ExercisePreset } from '../types/skeleton';

interface ExerciseLibraryProps {
  presets: ExercisePreset[];
  openSourceCatalog: ExercisePreset[];
  uploadedExercises: ExercisePreset[];
  customExercises: ExercisePreset[];
  activeId: string;
  isPlaying: boolean;
  onSelectExercise: (ex: ExercisePreset) => void;
  onCloneToCustom: (ex: ExercisePreset) => void;
  onImportMotionFile: (file: File) => void;
}

const CATEGORIES = ['精选健身', '下肢', '上肢', '核心', '全部435+', '自定义'] as const;

export const ExerciseLibrary: React.FC<ExerciseLibraryProps> = ({
  presets,
  openSourceCatalog,
  uploadedExercises,
  customExercises,
  activeId,
  isPlaying,
  onSelectExercise,
  onCloneToCustom,
  onImportMotionFile,
}) => {
  const [category, setCategory] = useState<(typeof CATEGORIES)[number]>('精选健身');
  const [searchQuery, setSearchQuery] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (category === '自定义') return customExercises;
    if (category === '全部435+') {
      const pool = [...uploadedExercises, ...presets, ...openSourceCatalog];
      if (!q) return pool.slice(0, 80);
      return pool
        .filter(
          (e) =>
            e.name.toLowerCase().includes(q) ||
            e.enName.toLowerCase().includes(q) ||
            e.id.toLowerCase().includes(q)
        )
        .slice(0, 100);
    }
    const base = [...uploadedExercises, ...presets];
    if (category === '精选健身') return base;
    if (category === '上肢') {
      return base.filter((e) => e.category === '上肢推' || e.category === '上肢拉');
    }
    return base.filter((e) => e.category === category);
  }, [category, customExercises, openSourceCatalog, presets, searchQuery, uploadedExercises]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Import BVH / GLB CTA */}
      <div
        style={{
          padding: '8px 10px 6px',
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          flexDirection: 'column',
          gap: 7,
        }}
      >
        <button
          onClick={() => fileInputRef.current?.click()}
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 6,
            width: '100%',
            padding: '6px 10px',
            borderRadius: 7,
            background: 'rgba(16, 185, 129, 0.14)',
            border: '1px solid rgba(16, 185, 129, 0.45)',
            color: '#6ee7b7',
            fontSize: 11.5,
            fontWeight: 600,
            cursor: 'pointer',
          }}
        >
          <Upload size={13} />
          <span>导入开源 BVH / Mixamo GLB 动捕</span>
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept=".bvh,.glb,.gltf"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) {
              onImportMotionFile(f);
              setCategory('精选健身');
            }
            e.target.value = '';
          }}
          style={{ display: 'none' }}
        />

        {/* Category Pills */}
        <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
          {CATEGORIES.map((cat) => {
            const active = category === cat;
            return (
              <button
                key={cat}
                onClick={() => setCategory(cat)}
                style={{
                  border: active ? '1px solid var(--border-active)' : '1px solid transparent',
                  background: active ? 'rgba(56, 189, 248, 0.16)' : 'rgba(24, 33, 50, 0.7)',
                  color: active ? '#7dd3fc' : '#94a3b8',
                  fontSize: 11,
                  padding: '3px 7px',
                  borderRadius: 6,
                  cursor: 'pointer',
                  fontWeight: active ? 600 : 400,
                }}
              >
                {cat}
                {cat === '自定义' && customExercises.length > 0 ? ` (${customExercises.length})` : ''}
              </button>
            );
          })}
        </div>

        {category === '全部435+' && (
          <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
            <Search size={13} color="#64748b" style={{ position: 'absolute', left: 9 }} />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder={`搜索 ${presets.length + openSourceCatalog.length} 个开源动作 (如 squat / yoga / cobra)`}
              style={{
                width: '100%',
                background: 'rgba(9, 13, 20, 0.75)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 6,
                padding: '5px 8px 5px 28px',
                color: '#f1f5f9',
                fontSize: 11.5,
                outline: 'none',
              }}
            />
          </div>
        )}
      </div>

      {/* Exercise Cards */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 10, display: 'flex', flexDirection: 'column', gap: 8 }}>
        {filtered.length === 0 ? (
          <div style={{ padding: 24, textAlign: 'center', color: 'var(--text-muted)', fontSize: 12.5 }}>
            {category === '自定义'
              ? '暂无自定义动作，点击任意动作卡片上的「克隆编辑」或切换至「自定义编排」即可创建！'
              : '未找到匹配的开源动作，试试其他英文关键词（如 squat / hinge / curl / stretch）'}
          </div>
        ) : (
          filtered.map((ex) => {
            const isActive = ex.id === activeId;
            const sourceBadge =
              ex.motionRef?.source === 'mesh2motion'
                ? 'CC0动捕'
                : ex.motionRef?.source === 'desk-break'
                ? 'MIT动作库'
                : ex.motionRef?.source === 'uploaded'
                ? '导入动捕'
                : null;

            return (
              <div
                key={ex.id}
                onClick={() => onSelectExercise(ex)}
                style={{
                  background: isActive ? 'rgba(14, 165, 233, 0.14)' : 'var(--bg-card)',
                  border: isActive ? '1px solid var(--border-active)' : '1px solid var(--border-subtle)',
                  borderRadius: 10,
                  padding: '9px 11px',
                  cursor: 'pointer',
                  transition: 'all 0.15s ease',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                    {ex.isCustom && <Sparkles size={13} color="#fbbf24" />}
                    <span
                      style={{
                        fontSize: 13,
                        fontWeight: 600,
                        color: 'var(--text-primary)',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {ex.name}
                    </span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexShrink: 0 }}>
                    {sourceBadge && (
                      <span
                        style={{
                          fontSize: 9.5,
                          padding: '1.5px 5px',
                          borderRadius: 4,
                          background:
                            ex.motionRef?.source === 'mesh2motion'
                              ? 'rgba(56, 189, 248, 0.16)'
                              : 'rgba(16, 185, 129, 0.16)',
                          border:
                            ex.motionRef?.source === 'mesh2motion'
                              ? '1px solid rgba(56, 189, 248, 0.45)'
                              : '1px solid rgba(16, 185, 129, 0.4)',
                          color: ex.motionRef?.source === 'mesh2motion' ? '#7dd3fc' : '#6ee7b7',
                          fontWeight: 600,
                        }}
                        title={ex.sourceCredit}
                      >
                        {sourceBadge}
                      </span>
                    )}
                    <span
                      style={{
                        fontSize: 10,
                        padding: '1.5px 6px',
                        borderRadius: 5,
                        background: ex.isCustom ? 'rgba(245, 158, 11, 0.15)' : 'rgba(148, 163, 184, 0.12)',
                        color: ex.isCustom ? '#fcd34d' : '#94a3b8',
                      }}
                    >
                      {ex.category}
                    </span>
                  </div>
                </div>

                <p
                  style={{
                    margin: '5px 0 7px',
                    fontSize: 11.5,
                    lineHeight: 1.4,
                    color: 'var(--text-secondary)',
                  }}
                >
                  {ex.description}
                </p>

                {isActive && ex.formCues && ex.formCues.length > 0 && (
                  <div
                    style={{
                      marginBottom: 7,
                      padding: '6px 8px',
                      borderRadius: 6,
                      background: 'rgba(9, 13, 20, 0.55)',
                      border: '1px solid rgba(56, 189, 248, 0.2)',
                      fontSize: 10.5,
                      color: '#bae6fd',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 3,
                    }}
                  >
                    <span style={{ fontWeight: 600, color: '#38bdf8' }}>
                      {ex.biomechanicsSource || ex.sourceCredit || '动作要点'}
                    </span>
                    {ex.formCues.map((cue, idx) => (
                      <span key={idx} style={{ color: '#cbd5e1', lineHeight: 1.35 }}>
                        • {cue}
                      </span>
                    ))}
                  </div>
                )}

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                  <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                    {ex.targetMuscles.slice(0, 2).map((m) => (
                      <span
                        key={m}
                        style={{
                          fontSize: 10,
                          padding: '1px 6px',
                          borderRadius: 4,
                          background: 'rgba(15, 23, 42, 0.6)',
                          color: '#cbd5e1',
                        }}
                      >
                        {m}
                      </span>
                    ))}
                  </div>

                  <div style={{ display: 'flex', gap: 6 }}>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onCloneToCustom(ex);
                      }}
                      title="采样并克隆为可编辑关键帧"
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 3,
                        background: 'rgba(255, 255, 255, 0.06)',
                        border: '1px solid var(--border-subtle)',
                        color: '#cbd5e1',
                        fontSize: 11,
                        padding: '3px 7px',
                        borderRadius: 5,
                        cursor: 'pointer',
                      }}
                    >
                      <CopyPlus size={11} />
                      <span>克隆编辑</span>
                    </button>

                    <span
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 3,
                        fontSize: 11,
                        color: isActive && isPlaying ? '#38bdf8' : '#94a3b8',
                        fontWeight: isActive ? 600 : 400,
                      }}
                    >
                      <Play size={11} fill={isActive && isPlaying ? '#38bdf8' : 'none'} />
                      {isActive ? (isPlaying ? '播放中' : '已选中') : `${(ex.motionRef?.duration ?? 2).toFixed(1)}s`}
                    </span>
                  </div>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
