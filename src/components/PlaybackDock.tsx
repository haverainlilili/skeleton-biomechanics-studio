import React from 'react';
import { Gauge, Maximize2, Pause, Play, SkipBack, SkipForward } from 'lucide-react';
import { getExerciseTotalDuration, getKeyframeNormalizedTime } from '../data/exercises';
import { ExercisePreset } from '../types/skeleton';

interface PlaybackDockProps {
  exercise: ExercisePreset;
  isPlaying: boolean;
  progress: number;
  amplitude: number;
  speed: number;
  onTogglePlay: () => void;
  onScrub: (norm: number) => void;
  onChangeAmplitude: (amp: number) => void;
  onChangeSpeed: (spd: number) => void;
  onJumpKeyframe: (index: number) => void;
}

export const PlaybackDock: React.FC<PlaybackDockProps> = ({
  exercise,
  isPlaying,
  progress,
  amplitude,
  speed,
  onTogglePlay,
  onScrub,
  onChangeAmplitude,
  onChangeSpeed,
  onJumpKeyframe,
}) => {
  const totalSec = getExerciseTotalDuration(exercise);
  const currentSec = progress * totalSec;

  const stepKeyframe = (dir: -1 | 1) => {
    const kfs = exercise.keyframes;
    if (kfs.length <= 1) return;
    const markers = kfs.map((_, i) => getKeyframeNormalizedTime(exercise, i));
    if (dir === 1) {
      const next = markers.findIndex((m) => m > progress + 0.02);
      onJumpKeyframe(next === -1 ? 0 : next);
    } else {
      let prev = 0;
      for (let i = markers.length - 1; i >= 0; i--) {
        if (markers[i] < progress - 0.02) {
          prev = i;
          break;
        }
      }
      onJumpKeyframe(prev);
    }
  };

  return (
    <div
      style={{
        position: 'absolute',
        bottom: 16,
        left: '50%',
        transform: 'translateX(-50%)',
        width: 'min(720px, calc(100% - 32px))',
        background: 'rgba(13, 19, 31, 0.90)',
        backdropFilter: 'blur(12px)',
        border: '1px solid var(--border-subtle)',
        borderRadius: 14,
        padding: '10px 14px',
        display: 'flex',
        flexDirection: 'column',
        gap: 9,
        boxShadow: '0 12px 32px rgba(0, 0, 0, 0.5)',
        zIndex: 15,
      }}
    >
      {/* Top Row: Play Controls + Keyframe Scrubber */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <button onClick={() => stepKeyframe(-1)} style={dockBtnStyle} title="上一关键帧">
            <SkipBack size={14} />
          </button>
          <button
            onClick={onTogglePlay}
            style={{
              ...dockBtnStyle,
              width: 34,
              height: 34,
              background: isPlaying ? 'rgba(245, 158, 11, 0.22)' : 'linear-gradient(135deg, #0ea5e9, #2563eb)',
              borderColor: isPlaying ? 'rgba(245, 158, 11, 0.6)' : 'rgba(56, 189, 248, 0.5)',
              color: isPlaying ? '#fcd34d' : '#fff',
            }}
            title={isPlaying ? '暂停' : '播放动作'}
          >
            {isPlaying ? <Pause size={15} /> : <Play size={15} fill="#fff" />}
          </button>
          <button onClick={() => stepKeyframe(1)} style={dockBtnStyle} title="下一关键帧">
            <SkipForward size={14} />
          </button>
        </div>

        {/* Scrubber Track with Keyframe Diamonds */}
        <div style={{ flex: 1, position: 'relative', display: 'flex', alignItems: 'center', height: 22 }}>
          <input
            type="range"
            className="studio-slider"
            min={0}
            max={0.999}
            step={0.002}
            value={progress}
            onChange={(e) => onScrub(parseFloat(e.target.value))}
          />
          {exercise.keyframes.map((kf, idx) => {
            const leftPct = getKeyframeNormalizedTime(exercise, idx) * 100;
            return (
              <button
                key={kf.id}
                onClick={() => onJumpKeyframe(idx)}
                title={`跳转至: ${kf.name}`}
                style={{
                  position: 'absolute',
                  left: `${leftPct}%`,
                  top: -2,
                  transform: 'translateX(-50%) rotate(45deg)',
                  width: 7,
                  height: 7,
                  background: '#fbbf24',
                  border: '1px solid #0f172a',
                  padding: 0,
                  cursor: 'pointer',
                  zIndex: 2,
                }}
              />
            );
          })}
        </div>

        <span
          style={{
            fontSize: 11.5,
            color: 'var(--text-secondary)',
            fontVariantNumeric: 'tabular-nums',
            minWidth: 74,
            textAlign: 'right',
          }}
        >
          {currentSec.toFixed(1)}s / {totalSec.toFixed(1)}s
        </span>
      </div>

      {/* Bottom Row: Amplitude (ROM) + Speed */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 18 }}>
        <div style={{ flex: 1, display: 'flex', alignItems: 'center', gap: 8 }}>
          <Maximize2 size={13} color="#38bdf8" />
          <span style={{ fontSize: 11.5, color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
            动作幅度 (ROM)
          </span>
          <input
            type="range"
            className="studio-slider"
            min={0.2}
            max={1.4}
            step={0.02}
            value={amplitude}
            onDoubleClick={() => onChangeAmplitude(1)}
            onChange={(e) => onChangeAmplitude(parseFloat(e.target.value))}
          />
          <span
            style={{
              fontSize: 11.5,
              fontWeight: 600,
              color: '#7dd3fc',
              width: 38,
              textAlign: 'right',
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            {Math.round(amplitude * 100)}%
          </span>
        </div>

        <div style={{ width: 1, height: 16, background: 'var(--border-subtle)' }} />

        <div style={{ width: 225, display: 'flex', alignItems: 'center', gap: 8 }}>
          <Gauge size={13} color="#f59e0b" />
          <span style={{ fontSize: 11.5, color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>倍速</span>
          <input
            type="range"
            className="studio-slider amber"
            min={0.25}
            max={2.0}
            step={0.05}
            value={speed}
            onDoubleClick={() => onChangeSpeed(1)}
            onChange={(e) => onChangeSpeed(parseFloat(e.target.value))}
          />
          <span
            style={{
              fontSize: 11.5,
              fontWeight: 600,
              color: '#fcd34d',
              width: 38,
              textAlign: 'right',
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            {speed.toFixed(2)}x
          </span>
        </div>
      </div>
    </div>
  );
};

const dockBtnStyle: React.CSSProperties = {
  width: 28,
  height: 28,
  borderRadius: 7,
  background: 'rgba(24, 33, 50, 0.8)',
  border: '1px solid var(--border-subtle)',
  color: '#e2e8f0',
  display: 'inline-flex',
  alignItems: 'center',
  justifyContent: 'center',
  cursor: 'pointer',
};
