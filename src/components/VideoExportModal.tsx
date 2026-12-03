import React, { useState } from 'react';
import { Film, X } from 'lucide-react';
import { VideoRecordOptions } from '../utils/videoRecorder';

interface VideoExportModalProps {
  open: boolean;
  exerciseName: string;
  cycleDurationSec: number;
  onClose: () => void;
  onStartRecord: (options: VideoRecordOptions) => void;
}

export const VideoExportModal: React.FC<VideoExportModalProps> = ({
  open,
  exerciseName,
  cycleDurationSec,
  onClose,
  onStartRecord,
}) => {
  const [mode, setMode] = useState<'cycle' | 'manual'>('cycle');
  const [cycles, setCycles] = useState<1 | 2 | 3>(1);
  const [resolution, setResolution] = useState<'720p' | '1080p'>('1080p');
  const [fps, setFps] = useState<30 | 60>(30);
  const [includeHud, setIncludeHud] = useState(true);

  if (!open) return null;

  const estDuration = (cycleDurationSec * cycles).toFixed(1);

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(5, 8, 14, 0.72)',
        backdropFilter: 'blur(6px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 50,
      }}
      onClick={onClose}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          width: 410,
          background: '#111827',
          border: '1px solid var(--border-subtle)',
          borderRadius: 14,
          padding: 18,
          boxShadow: '0 24px 56px rgba(0, 0, 0, 0.65)',
          display: 'flex',
          flexDirection: 'column',
          gap: 14,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Film size={18} color="#38bdf8" />
            <span style={{ fontSize: 15, fontWeight: 700 }}>导出当前视角动作视频</span>
          </div>
          <button
            onClick={onClose}
            style={{ background: 'transparent', border: 'none', color: '#94a3b8', cursor: 'pointer' }}
          >
            <X size={16} />
          </button>
        </div>

        <p style={{ margin: 0, fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
          将直接录制屏幕中当前 3D 机位视角（含光线、轨迹、重心线与可选实时角度标注），导出后自动下载。
        </p>

        {/* Mode */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <label style={labelStyle}>录制方式</label>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              onClick={() => setMode('cycle')}
              style={choiceBtnStyle(mode === 'cycle')}
            >
              自动录制完整周期
            </button>
            <button
              onClick={() => setMode('manual')}
              style={choiceBtnStyle(mode === 'manual')}
            >
              手动开始 / 随时停止
            </button>
          </div>
        </div>

        {mode === 'cycle' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <label style={labelStyle}>循环次数（预计时长约 {estDuration} 秒）</label>
            <div style={{ display: 'flex', gap: 8 }}>
              {([1, 2, 3] as const).map((c) => (
                <button key={c} onClick={() => setCycles(c)} style={choiceBtnStyle(cycles === c)}>
                  {c} 个完整循环
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Resolution + FPS */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <label style={labelStyle}>输出清晰度</label>
            <div style={{ display: 'flex', gap: 6 }}>
              {(['720p', '1080p'] as const).map((r) => (
                <button key={r} onClick={() => setResolution(r)} style={choiceBtnStyle(resolution === r)}>
                  {r}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <label style={labelStyle}>帧率</label>
            <div style={{ display: 'flex', gap: 6 }}>
              {([30, 60] as const).map((f) => (
                <button key={f} onClick={() => setFps(f)} style={choiceBtnStyle(fps === f)}>
                  {f} FPS
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* HUD Toggle */}
        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            background: 'var(--bg-card)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 8,
            padding: '9px 11px',
            cursor: 'pointer',
            fontSize: 12.5,
          }}
        >
          <span>叠加实时关节角度与动作标题水印</span>
          <input
            type="checkbox"
            checked={includeHud}
            onChange={(e) => setIncludeHud(e.target.checked)}
          />
        </label>

        {/* Actions */}
        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 4 }}>
          <button
            onClick={onClose}
            style={{
              background: 'transparent',
              border: '1px solid var(--border-subtle)',
              color: '#cbd5e1',
              padding: '7px 14px',
              borderRadius: 8,
              fontSize: 12.5,
              cursor: 'pointer',
            }}
          >
            取消
          </button>
          <button
            onClick={() =>
              onStartRecord({
                mode,
                cycles,
                resolution,
                fps,
                includeHud,
                exerciseName,
              })
            }
            style={{
              background: 'linear-gradient(135deg, #0ea5e9, #2563eb)',
              border: 'none',
              color: '#ffffff',
              padding: '7px 16px',
              borderRadius: 8,
              fontSize: 12.5,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            开始录制当前视角
          </button>
        </div>
      </div>
    </div>
  );
};

const labelStyle: React.CSSProperties = {
  fontSize: 11.5,
  color: 'var(--text-secondary)',
  fontWeight: 600,
};

const choiceBtnStyle = (active: boolean): React.CSSProperties => ({
  flex: 1,
  padding: '6px 8px',
  borderRadius: 7,
  fontSize: 12,
  cursor: 'pointer',
  background: active ? 'rgba(14, 165, 233, 0.2)' : 'rgba(24, 33, 50, 0.7)',
  border: active ? '1px solid var(--border-active)' : '1px solid var(--border-subtle)',
  color: active ? '#7dd3fc' : '#94a3b8',
  fontWeight: active ? 600 : 400,
});
