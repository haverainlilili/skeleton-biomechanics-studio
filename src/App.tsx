import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, Layers, Loader2, Sparkles } from 'lucide-react';
import { CustomMotionEditor } from './components/CustomMotionEditor';
import { EngineCompareStudio } from './components/EngineCompareStudio';
import { H3ShowcaseGallery } from './components/H3ShowcaseGallery';
import { RealtimeAvatarStudio } from './components/RealtimeAvatarStudio';
import { ExerciseLibrary } from './components/ExerciseLibrary';
import { JointControlsPanel } from './components/JointControlsPanel';
import { PlaybackDock } from './components/PlaybackDock';
import { TopBar } from './components/TopBar';
import { VideoExportModal } from './components/VideoExportModal';
import {
  getExerciseTotalDuration,
  getKeyframeNormalizedTime,
  PRESET_EXERCISES,
  sampleExercisePose,
} from './data/exercises';
import {
  clonePose,
  createDefaultModifiers,
  createNeutralPose,
  createZeroPose,
  JOINT_META_MAP,
} from './data/joints';
import { getJointDisplayName, SceneManager } from './skeleton/SceneManager';
import {
  AxisKey,
  BiomechanicsTelemetry,
  CameraPreset,
  ExercisePreset,
  FaultPreset,
  JointId,
  Keyframe,
  Pose,
  PostureModifiers,
  VisualOptions,
} from './types/skeleton';
import { VideoRecordOptions, ViewportVideoRecorder } from './utils/videoRecorder';

const STORAGE_KEY = 'osteofit_custom_exercises_v1';

function loadCustomExercises(): ExercisePreset[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

interface LegacyStudioProps {
  studioMode: 'compare' | 'realtime' | 'h3' | 'legacy';
  onChangeStudioMode: (mode: 'compare' | 'realtime' | 'h3' | 'legacy') => void;
}

function LegacySkeletonStudio({ studioMode, onChangeStudioMode }: LegacyStudioProps) {
  const [customExercises, setCustomExercises] = useState<ExercisePreset[]>(loadCustomExercises);
  const [openSourceCatalog, setOpenSourceCatalog] = useState<ExercisePreset[]>([]);
  const [uploadedExercises, setUploadedExercises] = useState<ExercisePreset[]>([]);
  const [activeExerciseId, setActiveExerciseId] = useState<string>(PRESET_EXERCISES[0].id);
  const [leftTab, setLeftTab] = useState<'library' | 'editor'>('library');

  const allExercises = useMemo(
    () => [...customExercises, ...uploadedExercises, ...PRESET_EXERCISES, ...openSourceCatalog],
    [customExercises, uploadedExercises, openSourceCatalog]
  );

  const activeExercise = useMemo(
    () => allExercises.find((e) => e.id === activeExerciseId) ?? PRESET_EXERCISES[0],
    [allExercises, activeExerciseId]
  );

  const [skeletonReady, setSkeletonReady] = useState(false);
  const [skeletonError, setSkeletonError] = useState<string | null>(null);

  const [isPlaying, setIsPlaying] = useState(true);
  const [manualOverride, setManualOverride] = useState(false);
  const [jointEditMode, setJointEditMode] = useState<'overlay' | 'freeze'>('overlay');
  const [progress, setProgress] = useState(0);
  const [amplitude, setAmplitude] = useState(1.0);
  const [speed, setSpeed] = useState(1.0);
  const [pose, setPose] = useState<Pose>(() => clonePose(PRESET_EXERCISES[0].keyframes[0].pose));
  const [jointOffsets, setJointOffsets] = useState<Pose>(createZeroPose);
  const [modifiers, setModifiers] = useState<PostureModifiers>(createDefaultModifiers);

  const [telemetry, setTelemetry] = useState<BiomechanicsTelemetry>({
    mode: 'ik',
    trunkLeanDeg: 0,
    hipFlexDeg: 0,
    kneeFlexDeg: 0,
    ankleDorsiDeg: 0,
    elbowFlexDeg: 0,
    footLocked: true,
    diagnostics: [{ label: '开源动捕标准力线', level: 'good' }],
  });
  const [selectedJoint, setSelectedJoint] = useState<JointId | null>(null);
  const [symmetry, setSymmetry] = useState(true);

  const [visuals, setVisuals] = useState<VisualOptions>({
    showAngles: true,
    showTrail: true,
    showCoM: true,
    showMuscles: false,
    showGrid: true,
    equipment: PRESET_EXERCISES[0].recommendedEquipment,
  });

  const [hoverInfo, setHoverInfo] = useState<{
    id: JointId | null;
    boneName: string | null;
    x: number;
    y: number;
  }>({
    id: null,
    boneName: null,
    x: 0,
    y: 0,
  });

  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSec, setRecordingSec] = useState(0);
  const [toast, setToast] = useState<{ text: string; tone: 'info' | 'error' } | null>(null);

  const viewportRef = useRef<HTMLDivElement>(null);
  const hudCanvasRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<SceneManager | null>(null);
  const recorderRef = useRef<ViewportVideoRecorder>(new ViewportVideoRecorder());

  const isPlayingRef = useRef(isPlaying);
  const manualOverrideRef = useRef(manualOverride);
  const progressRef = useRef(progress);
  const amplitudeRef = useRef(amplitude);
  const speedRef = useRef(speed);
  const modifiersRef = useRef(modifiers);
  const jointOffsetsRef = useRef(jointOffsets);
  const activeExerciseRef = useRef(activeExercise);
  const cycleTargetRef = useRef<{ active: boolean; accumulatedCycles: number; targetCycles: number }>({
    active: false,
    accumulatedCycles: 0,
    targetCycles: 1,
  });

  isPlayingRef.current = isPlaying;
  manualOverrideRef.current = manualOverride;
  amplitudeRef.current = amplitude;
  speedRef.current = speed;
  modifiersRef.current = modifiers;
  jointOffsetsRef.current = jointOffsets;
  activeExerciseRef.current = activeExercise;

  const showToast = useCallback((text: string, tone: 'info' | 'error' = 'info') => {
    setToast({ text, tone });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 4200);
    return () => clearTimeout(t);
  }, [toast]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(customExercises));
    } catch {
      // Ignore quota issues
    }
  }, [customExercises]);

  const applyFrameForExercise = useCallback(
    (
      ex: ExercisePreset,
      norm: number,
      amp: number,
      mods: PostureModifiers,
      offs: Pose,
      recordTrail: boolean
    ) => {
      const scene = sceneRef.current;
      if (!scene || !scene.isReady()) return;

      if (ex.motionRef) {
        const res = scene.updateRetargetedClip(
          ex.motionRef.source,
          ex.motionRef.clipName,
          norm,
          amp,
          ex.motionRef.groundContact ?? 'feet',
          mods,
          offs,
          recordTrail
        );
        if (res) {
          setPose(res.pose);
          setTelemetry(res.telemetry);
        }
      } else {
        const { pose: sampled } = sampleExercisePose(ex, norm, amp);
        setPose(sampled);
        const tel = scene.updatePose(sampled, ex.groundMode, recordTrail);
        if (tel) setTelemetry(tel);
      }
    },
    []
  );

  // Initialize Three.js SceneManager + load skeleton & open-source animation libraries
  useEffect(() => {
    const container = viewportRef.current;
    const hud = hudCanvasRef.current;
    if (!container || !hud) return;

    const manager = new SceneManager(container, hud, {
      onSelectJoint: (id) => setSelectedJoint(id),
      onHoverJoint: (id, boneName, x, y) => setHoverInfo({ id, boneName, x, y }),
      onSkeletonReady: (catalog) => {
        setSkeletonReady(true);
        const curatedIds = new Set(PRESET_EXERCISES.map((p) => p.motionRef?.clipName));
        const neutral = createNeutralPose();

        const extraDb: ExercisePreset[] = catalog.deskBreak
          .filter((item) => !curatedIds.has(item.id))
          .map((item) => {
            const isFloor = /lying|plank|cobra|cat-cow|bird-dog|child|sphinx|bridge|dead-bug|curl-up|superman|swimmer|prone/i.test(
              `${item.id} ${item.category}`
            );
            return {
              id: `db-${item.id}`,
              name: item.en,
              enName: item.id,
              category: '全部开源',
              sourceCredit: 'Desk-Break MIT 动作库',
              biomechanicsSource: `开源分类: ${item.category}`,
              description: item.steps_en?.[0] || `Desk-Break MIT 开源骨骼动作 (${item.category})。`,
              targetMuscles: ['核心肌群'],
              recommendedEquipment: 'none',
              groundMode: isFloor ? 'plank' : 'feet',
              motionRef: {
                source: 'desk-break',
                clipName: item.id,
                duration: item.duration,
                groundContact: isFloor ? 'all' : 'feet',
              },
              keyframes: [
                { id: `${item.id}-0`, name: '起始位', duration: item.duration * 0.5, pose: neutral },
                { id: `${item.id}-1`, name: '中段位', duration: item.duration * 0.5, pose: neutral },
              ],
            };
          });

        const extraM2m: ExercisePreset[] = catalog.mesh2Motion
          .filter((name) => !curatedIds.has(name) && name !== 'Rest Pose')
          .map((name) => ({
            id: `m2m-${name}`,
            name: `${name} (MoCap)`,
            enName: name,
            category: '全部开源',
            sourceCredit: 'Mesh2Motion CC0 动捕',
            biomechanicsSource: 'CC0 开源动捕数据',
            description: `Mesh2Motion CC0 动作剪辑 (${name})。`,
            targetMuscles: ['核心肌群'],
            recommendedEquipment: 'none',
            groundMode: 'feet',
            motionRef: {
              source: 'mesh2motion',
              clipName: name,
              duration: 1.6,
              groundContact: /sleep|crawl|land|pushup|death/i.test(name) ? 'all' : /jump|backflip/i.test(name) ? 'jump' : 'feet',
            },
            keyframes: [
              { id: `${name}-0`, name: '帧 A', duration: 0.8, pose: neutral },
              { id: `${name}-1`, name: '帧 B', duration: 0.8, pose: neutral },
            ],
          }));

        setOpenSourceCatalog([...extraM2m, ...extraDb]);

        const ex = activeExerciseRef.current;
        if (ex.motionRef) {
          const res = manager.updateRetargetedClip(
            ex.motionRef.source,
            ex.motionRef.clipName,
            progressRef.current,
            amplitudeRef.current,
            ex.motionRef.groundContact ?? 'feet',
            modifiersRef.current,
            jointOffsetsRef.current,
            false
          );
          if (res) {
            setPose(res.pose);
            setTelemetry(res.telemetry);
          }
        } else {
          manager.updatePose(pose, ex.groundMode, false);
        }
      },
      onSkeletonError: (msg) => {
        setSkeletonError(msg);
      },
    });
    sceneRef.current = manager;

    return () => {
      manager.dispose();
      sceneRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    sceneRef.current?.setVisualOptions(visuals, activeExercise.targetMuscles);
  }, [visuals, activeExercise, skeletonReady]);

  useEffect(() => {
    sceneRef.current?.setHudMeta(activeExercise.name, amplitude);
  }, [activeExercise.name, amplitude]);

  useEffect(() => {
    sceneRef.current?.setSelectedJoint(selectedJoint);
  }, [selectedJoint]);

  useEffect(() => {
    if (!isPlaying && manualOverride && sceneRef.current?.isReady()) {
      const tel = sceneRef.current.updatePose(pose, activeExercise.groundMode, false);
      if (tel) setTelemetry(tel);
    }
  }, [pose, isPlaying, manualOverride, activeExercise.groundMode]);

  useEffect(() => {
    if (!isPlaying && !manualOverride && activeExercise.motionRef && sceneRef.current?.isReady()) {
      applyFrameForExercise(
        activeExercise,
        progressRef.current,
        amplitudeRef.current,
        modifiers,
        jointOffsets,
        false
      );
    }
  }, [modifiers, jointOffsets, isPlaying, manualOverride, activeExercise, applyFrameForExercise]);

  // Playback animation loop
  useEffect(() => {
    let raf = 0;
    let lastTime = performance.now();
    let lastUiSync = 0;

    const step = (now: number) => {
      raf = requestAnimationFrame(step);
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const scene = sceneRef.current;
      if (!scene || !scene.isReady() || !isPlayingRef.current || manualOverrideRef.current) return;

      const ex = activeExerciseRef.current;
      const total = getExerciseTotalDuration(ex);
      const deltaNorm = (dt * speedRef.current) / Math.max(0.15, total);

      progressRef.current = (progressRef.current + deltaNorm) % 1;

      if (ex.motionRef) {
        const res = scene.updateRetargetedClip(
          ex.motionRef.source,
          ex.motionRef.clipName,
          progressRef.current,
          amplitudeRef.current,
          ex.motionRef.groundContact ?? 'feet',
          modifiersRef.current,
          jointOffsetsRef.current,
          true
        );
        if (res && now - lastUiSync > 35) {
          lastUiSync = now;
          setProgress(progressRef.current);
          setPose(res.pose);
          setTelemetry(res.telemetry);
        }
      } else {
        const { pose: sampled } = sampleExercisePose(ex, progressRef.current, amplitudeRef.current);
        const tel = scene.updatePose(sampled, ex.groundMode, true);
        if (now - lastUiSync > 35) {
          lastUiSync = now;
          setProgress(progressRef.current);
          setPose(sampled);
          if (tel) setTelemetry(tel);
        }
      }

      if (cycleTargetRef.current.active) {
        cycleTargetRef.current.accumulatedCycles += deltaNorm;
        if (cycleTargetRef.current.accumulatedCycles >= cycleTargetRef.current.targetCycles) {
          cycleTargetRef.current.active = false;
          recorderRef.current.stop();
        }
      }
    };

    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, []);

  const handleSelectExercise = useCallback(
    (ex: ExercisePreset) => {
      const defMods = createDefaultModifiers();
      const zeroOffs = createZeroPose();
      setActiveExerciseId(ex.id);
      setManualOverride(!ex.motionRef);
      setJointEditMode(ex.motionRef ? 'overlay' : 'freeze');
      setModifiers(defMods);
      modifiersRef.current = defMods;
      setJointOffsets(zeroOffs);
      jointOffsetsRef.current = zeroOffs;
      progressRef.current = 0;
      setProgress(0);
      setAmplitude(1.0);
      amplitudeRef.current = 1.0;
      setVisuals((prev) => ({ ...prev, equipment: ex.recommendedEquipment }));
      sceneRef.current?.clearTrails();
      applyFrameForExercise(ex, 0, 1.0, defMods, zeroOffs, false);
      setIsPlaying(Boolean(ex.motionRef) || ex.keyframes.length > 1);
    },
    [applyFrameForExercise]
  );

  const handleImportMotionFile = useCallback(
    async (file: File) => {
      const scene = sceneRef.current;
      if (!scene) return;
      try {
        const imported = await scene.importMotionFile(file);
        if (imported.length > 0) {
          setUploadedExercises((prev) => [...imported, ...prev]);
          handleSelectExercise(imported[0]);
          showToast(`已成功导入并重定向 ${imported.length} 段骨骼动作: ${imported[0].name}`);
        }
      } catch (err) {
        showToast(err instanceof Error ? err.message : '导入骨骼动作失败', 'error');
      }
    },
    [handleSelectExercise, showToast]
  );

  const handleCloneToCustom = useCallback(
    (ex: ExercisePreset) => {
      let clonedKeyframes: Keyframe[];

      if (ex.motionRef && sceneRef.current?.isReady()) {
        const samplePhases = [0, 0.25, 0.5, 0.75];
        const segDur = Math.max(0.25, ex.motionRef.duration / samplePhases.length);
        clonedKeyframes = samplePhases.map((p, idx) => {
          const res = sceneRef.current!.updateRetargetedClip(
            ex.motionRef!.source,
            ex.motionRef!.clipName,
            p,
            amplitudeRef.current,
            ex.motionRef!.groundContact ?? 'feet',
            modifiersRef.current,
            jointOffsetsRef.current,
            false
          );
          return {
            id: `kf-${Date.now()}-${idx}`,
            name: `采样帧 ${idx + 1}`,
            duration: segDur,
            pose: res ? clonePose(res.pose) : clonePose(pose),
          };
        });
      } else {
        clonedKeyframes = ex.keyframes.map((k, idx) => ({
          ...k,
          id: `kf-${Date.now()}-${idx}`,
          pose: clonePose(k.pose),
        }));
      }

      const newId = `custom-${Date.now()}`;
      const cloned: ExercisePreset = {
        ...ex,
        motionRef: undefined,
        id: newId,
        name: `${ex.name} (自定义)`,
        category: '自定义',
        isCustom: true,
        keyframes: clonedKeyframes,
      };
      setCustomExercises((prev) => [cloned, ...prev]);
      setActiveExerciseId(newId);
      setLeftTab('editor');
      setManualOverride(true);
      setJointEditMode('freeze');
      setIsPlaying(false);
      progressRef.current = 0;
      setProgress(0);
      const firstPose = clonePose(cloned.keyframes[0].pose);
      setPose(firstPose);
      sceneRef.current?.clearTrails();
      sceneRef.current?.updatePose(firstPose, cloned.groundMode, false);
      showToast(`已采样并克隆「${ex.name}」至自定义关键帧编辑器`);
    },
    [pose, showToast]
  );

  const handleCreateNewCustom = useCallback(() => {
    const newId = `custom-${Date.now()}`;
    const fresh: ExercisePreset = {
      id: newId,
      name: `我的自定义动作 ${customExercises.length + 1}`,
      enName: 'Custom Motion',
      category: '自定义',
      description: '用户自编排骨骼动作关键帧序列。',
      targetMuscles: ['核心肌群'],
      recommendedEquipment: visuals.equipment,
      groundMode: 'feet',
      isCustom: true,
      keyframes: [
        {
          id: `kf-${Date.now()}-0`,
          name: '起始姿态',
          duration: 0.9,
          pose: clonePose(pose),
        },
      ],
    };
    setCustomExercises((prev) => [fresh, ...prev]);
    setActiveExerciseId(newId);
    setLeftTab('editor');
    setManualOverride(true);
    setJointEditMode('freeze');
    setIsPlaying(false);
    showToast('已创建新自定义动作，右侧调好角度后点击「捕捉当前姿态为关键帧」');
  }, [customExercises.length, pose, showToast, visuals.equipment]);

  const handleUpdateCustom = useCallback((updated: ExercisePreset) => {
    setCustomExercises((prev) => prev.map((e) => (e.id === updated.id ? updated : e)));
  }, []);

  const handleDeleteCustom = useCallback(
    (id: string) => {
      setCustomExercises((prev) => prev.filter((e) => e.id !== id));
      if (activeExerciseId === id) {
        handleSelectExercise(PRESET_EXERCISES[0]);
      }
      showToast('已删除自定义动作');
    },
    [activeExerciseId, handleSelectExercise, showToast]
  );

  const handlePreviewKeyframe = useCallback(
    (kf: Keyframe, index: number) => {
      setIsPlaying(false);
      setManualOverride(true);
      const norm = getKeyframeNormalizedTime(activeExercise, index);
      progressRef.current = norm;
      setProgress(norm);
      const p = clonePose(kf.pose);
      setPose(p);
      const tel = sceneRef.current?.updatePose(p, activeExercise.groundMode, false);
      if (tel) setTelemetry(tel);
    },
    [activeExercise]
  );

  const handleChangeModifier = useCallback(
    (key: keyof PostureModifiers, value: number) => {
      if (activeExerciseRef.current.motionRef) {
        setManualOverride(false);
      }
      setModifiers((prev) => {
        const next = { ...prev, [key]: value };
        modifiersRef.current = next;
        return next;
      });
    },
    []
  );

  const handleApplyFaultPreset = useCallback((preset: FaultPreset) => {
    if (activeExerciseRef.current.motionRef) {
      setManualOverride(false);
    }
    const nextMods: PostureModifiers = { ...createDefaultModifiers(), ...preset.modifiers };
    const zeroOffs = createZeroPose();
    setModifiers(nextMods);
    modifiersRef.current = nextMods;
    setJointOffsets(zeroOffs);
    jointOffsetsRef.current = zeroOffs;
    sceneRef.current?.clearTrails();
  }, []);

  const handleResetModifiers = useCallback(() => {
    const defMods = createDefaultModifiers();
    setModifiers(defMods);
    modifiersRef.current = defMods;
    if (activeExerciseRef.current.motionRef) {
      setManualOverride(false);
    }
    sceneRef.current?.clearTrails();
  }, []);

  const handleChangeJointEditMode = useCallback(
    (mode: 'overlay' | 'freeze') => {
      setJointEditMode(mode);
      if (mode === 'freeze') {
        setIsPlaying(false);
        setManualOverride(true);
      } else if (activeExerciseRef.current.motionRef) {
        setManualOverride(false);
      }
    },
    []
  );

  const handleChangeAngle = useCallback(
    (jointId: JointId, axis: AxisKey, value: number) => {
      if (jointEditMode === 'overlay' && activeExerciseRef.current.motionRef) {
        setManualOverride(false);
        setJointOffsets((prev) => {
          const next = clonePose(prev);
          next[jointId][axis] = value;
          if (symmetry) {
            const mirrorId = JOINT_META_MAP[jointId]?.mirrorId;
            if (mirrorId) {
              next[mirrorId][axis] = value;
            }
          }
          jointOffsetsRef.current = next;
          return next;
        });
      } else {
        if (isPlaying) {
          setIsPlaying(false);
        }
        setManualOverride(true);
        setPose((prev) => {
          const next = clonePose(prev);
          next[jointId][axis] = value;
          if (symmetry) {
            const mirrorId = JOINT_META_MAP[jointId]?.mirrorId;
            if (mirrorId) {
              next[mirrorId][axis] = value;
            }
          }
          return next;
        });
      }
    },
    [isPlaying, jointEditMode, symmetry]
  );

  const handleResetPoseOrOffsets = useCallback(() => {
    if (jointEditMode === 'overlay' && activeExerciseRef.current.motionRef) {
      const zero = createZeroPose();
      setJointOffsets(zero);
      jointOffsetsRef.current = zero;
    } else {
      setIsPlaying(false);
      setManualOverride(true);
      const neutral = createNeutralPose();
      setPose(neutral);
      sceneRef.current?.clearTrails();
      const tel = sceneRef.current?.updatePose(neutral, activeExercise.groundMode, false);
      if (tel) setTelemetry(tel);
    }
  }, [activeExercise.groundMode, jointEditMode]);

  const handleTogglePlay = useCallback(() => {
    setIsPlaying((prev) => {
      const next = !prev;
      if (next && activeExerciseRef.current.motionRef) {
        setManualOverride(false);
        if (jointEditMode === 'freeze') {
          setJointEditMode('overlay');
        }
      }
      return next;
    });
  }, [jointEditMode]);

  const handleScrub = useCallback(
    (norm: number) => {
      setIsPlaying(false);
      setManualOverride(!activeExercise.motionRef);
      progressRef.current = norm;
      setProgress(norm);
      applyFrameForExercise(
        activeExercise,
        norm,
        amplitude,
        modifiersRef.current,
        jointOffsetsRef.current,
        false
      );
    },
    [activeExercise, amplitude, applyFrameForExercise]
  );

  const handleJumpKeyframe = useCallback(
    (index: number) => {
      const norm = getKeyframeNormalizedTime(activeExercise, index);
      handleScrub(norm);
    },
    [activeExercise, handleScrub]
  );

  const handleChangeAmplitude = useCallback(
    (amp: number) => {
      setAmplitude(amp);
      amplitudeRef.current = amp;
      if (!isPlaying) {
        setManualOverride(!activeExercise.motionRef);
        applyFrameForExercise(
          activeExercise,
          progressRef.current,
          amp,
          modifiersRef.current,
          jointOffsetsRef.current,
          false
        );
      }
    },
    [activeExercise, applyFrameForExercise, isPlaying]
  );

  const handleStartRecord = useCallback(
    async (opts: VideoRecordOptions) => {
      const scene = sceneRef.current;
      if (!scene) return;
      setExportModalOpen(false);
      setRecordingSec(0);
      setIsRecording(true);

      if (opts.mode === 'cycle') {
        progressRef.current = 0;
        setProgress(0);
        scene.clearTrails();
        if (activeExerciseRef.current.motionRef) {
          setManualOverride(false);
        }
        cycleTargetRef.current = {
          active: true,
          accumulatedCycles: 0,
          targetCycles: opts.cycles,
        };
        setIsPlaying(true);
      } else {
        cycleTargetRef.current.active = false;
      }

      try {
        const result = await recorderRef.current.start(scene, opts, (sec) => {
          setRecordingSec(sec);
        });
        setIsRecording(false);
        const mb = (result.sizeBytes / (1024 * 1024)).toFixed(2);
        showToast(`视频已导出: ${result.filename} (${result.durationSec.toFixed(1)}s · ${mb} MB)`);
      } catch (err) {
        setIsRecording(false);
        cycleTargetRef.current.active = false;
        showToast(err instanceof Error ? err.message : '视频录制失败', 'error');
      }
    },
    [showToast]
  );

  const handleStopRecording = useCallback(() => {
    cycleTargetRef.current.active = false;
    recorderRef.current.stop();
  }, []);

  const cycleDurationSec = useMemo(
    () => getExerciseTotalDuration(activeExercise) / Math.max(0.25, speed),
    [activeExercise, speed]
  );

  const activeWarnings = telemetry.diagnostics.filter((d) => d.level !== 'good');

  return (
    <div style={{ display: 'flex', flexDirection: 'column', width: '100vw', height: '100vh', overflow: 'hidden' }}>
      <TopBar
        activeExercise={activeExercise}
        visuals={visuals}
        onUpdateVisuals={(patch) => setVisuals((prev) => ({ ...prev, ...patch }))}
        onCameraPreset={(preset: CameraPreset) => sceneRef.current?.setCameraPreset(preset)}
        isRecording={isRecording}
        recordingSec={recordingSec}
        onOpenExport={() => setExportModalOpen(true)}
        onStopRecording={handleStopRecording}
        studioMode={studioMode}
        onChangeStudioMode={onChangeStudioMode}
      />

      <div style={{ flex: 1, display: 'flex', minHeight: 0, position: 'relative' }}>
        {/* Left Sidebar */}
        <aside
          style={{
            width: 300,
            background: 'var(--bg-panel)',
            borderRight: '1px solid var(--border-subtle)',
            display: 'flex',
            flexDirection: 'column',
            height: '100%',
            flexShrink: 0,
          }}
        >
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              padding: 6,
              gap: 6,
              borderBottom: '1px solid var(--border-subtle)',
            }}
          >
            <button
              onClick={() => setLeftTab('library')}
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
                border: leftTab === 'library' ? '1px solid var(--border-active)' : '1px solid transparent',
                background: leftTab === 'library' ? 'rgba(14, 165, 233, 0.16)' : 'transparent',
                color: leftTab === 'library' ? '#7dd3fc' : '#94a3b8',
              }}
            >
              <Layers size={13} />
              <span>开源动作库</span>
            </button>
            <button
              onClick={() => setLeftTab('editor')}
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
                border: leftTab === 'editor' ? '1px solid rgba(245, 158, 11, 0.55)' : '1px solid transparent',
                background: leftTab === 'editor' ? 'rgba(245, 158, 11, 0.16)' : 'transparent',
                color: leftTab === 'editor' ? '#fcd34d' : '#94a3b8',
              }}
            >
              <Sparkles size={13} />
              <span>自定义编排</span>
            </button>
          </div>

          <div style={{ flex: 1, minHeight: 0 }}>
            {leftTab === 'library' ? (
              <ExerciseLibrary
                presets={PRESET_EXERCISES}
                openSourceCatalog={openSourceCatalog}
                uploadedExercises={uploadedExercises}
                customExercises={customExercises}
                activeId={activeExercise.id}
                isPlaying={isPlaying}
                onSelectExercise={handleSelectExercise}
                onCloneToCustom={handleCloneToCustom}
                onImportMotionFile={handleImportMotionFile}
              />
            ) : (
              <CustomMotionEditor
                customExercises={customExercises}
                activeExercise={activeExercise}
                currentPose={pose}
                onSelectExercise={handleSelectExercise}
                onCreateNew={handleCreateNewCustom}
                onUpdateCustom={handleUpdateCustom}
                onDeleteCustom={handleDeleteCustom}
                onPreviewKeyframe={handlePreviewKeyframe}
                onImportCustom={(ex) => {
                  setCustomExercises((prev) => [ex, ...prev]);
                  setActiveExerciseId(ex.id);
                  setManualOverride(true);
                  setIsPlaying(false);
                  showToast(`已导入动作「${ex.name}」`);
                }}
              />
            )}
          </div>
        </aside>

        {/* Center 3D Studio Viewport */}
        <main style={{ flex: 1, position: 'relative', minWidth: 0, height: '100%', background: '#0b1018' }}>
          <div ref={viewportRef} style={{ width: '100%', height: '100%' }} />
          <canvas
            ref={hudCanvasRef}
            style={{
              position: 'absolute',
              inset: 0,
              pointerEvents: 'none',
              zIndex: 5,
            }}
          />

          {!skeletonReady && !skeletonError && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                background: 'rgba(11, 16, 24, 0.86)',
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
              <div>正在加载 BodyParts3D 医学骨骼与 510 组开源动捕动作库...</div>
            </div>
          )}

          {skeletonError && (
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
                padding: 24,
              }}
            >
              {skeletonError}
            </div>
          )}

          {/* Top-Left Telemetry & Live Fault Warnings */}
          <div
            style={{
              position: 'absolute',
              top: 12,
              left: 14,
              display: 'flex',
              flexDirection: 'column',
              gap: 5,
              pointerEvents: 'none',
              zIndex: 8,
            }}
          >
            <div
              style={{
                fontSize: 11,
                color: 'rgba(148, 163, 184, 0.85)',
                background: 'rgba(11, 16, 24, 0.68)',
                padding: '4px 10px',
                borderRadius: 999,
                border: '1px solid rgba(148, 163, 184, 0.14)',
                width: 'fit-content',
              }}
            >
              左键旋转 · 滚轮缩放 · 右键平移 · 单击骨骼微调
            </div>

            {skeletonReady && (
              <div
                style={{
                  fontSize: 11,
                  color: telemetry.mode === 'ik' ? '#6ee7b7' : '#fcd34d',
                  background: 'rgba(11, 16, 24, 0.72)',
                  padding: '4px 10px',
                  borderRadius: 8,
                  border:
                    telemetry.mode === 'ik'
                      ? '1px solid rgba(16, 185, 129, 0.35)'
                      : '1px solid rgba(245, 158, 11, 0.35)',
                  width: 'fit-content',
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                {activeExercise.motionRef ? '开源动捕重定向' : '手动 FK'} · 躯干 {telemetry.trunkLeanDeg}° · 屈髋{' '}
                {telemetry.hipFlexDeg}° · 屈膝 {telemetry.kneeFlexDeg}° · 屈肘 {telemetry.elbowFlexDeg}°
              </div>
            )}

            {skeletonReady && activeWarnings.length > 0 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                {activeWarnings.map((w, idx) => (
                  <span
                    key={idx}
                    style={{
                      fontSize: 11,
                      fontWeight: 600,
                      padding: '3px 8px',
                      borderRadius: 6,
                      background:
                        w.level === 'danger' ? 'rgba(127, 29, 29, 0.85)' : 'rgba(120, 53, 15, 0.85)',
                      border:
                        w.level === 'danger'
                          ? '1px solid rgba(239, 68, 68, 0.7)'
                          : '1px solid rgba(245, 158, 11, 0.7)',
                      color: w.level === 'danger' ? '#fecaca' : '#fde68a',
                    }}
                  >
                    ⚠️ {w.label}
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Open-Source Attribution */}
          <div
            style={{
              position: 'absolute',
              bottom: 6,
              right: 10,
              fontSize: 10,
              color: 'rgba(148, 163, 184, 0.55)',
              pointerEvents: 'none',
              zIndex: 8,
            }}
          >
            骨骼: BodyParts3D (CC BY-SA 2.1 JP) · 动作: Desk-Break (MIT) / Mesh2Motion (CC0)
          </div>

          {/* Hover Joint & CT Bone Tooltip */}
          {hoverInfo.id && (
            <div
              style={{
                position: 'fixed',
                left: hoverInfo.x + 14,
                top: hoverInfo.y - 12,
                background: 'rgba(15, 23, 42, 0.94)',
                border: '1px solid rgba(56, 189, 248, 0.5)',
                color: '#f1f5f9',
                fontSize: 11.5,
                padding: '4px 9px',
                borderRadius: 6,
                pointerEvents: 'none',
                zIndex: 40,
                boxShadow: '0 4px 14px rgba(0,0,0,0.45)',
              }}
            >
              <span style={{ fontWeight: 600 }}>{getJointDisplayName(hoverInfo.id)}</span>
              {hoverInfo.boneName && (
                <span style={{ color: '#94a3b8', marginLeft: 6, fontSize: 10.5 }}>
                  ({hoverInfo.boneName})
                </span>
              )}
            </div>
          )}

          {/* Recording Banner */}
          {isRecording && (
            <div
              style={{
                position: 'absolute',
                top: 12,
                right: 16,
                display: 'flex',
                alignItems: 'center',
                gap: 7,
                background: 'rgba(127, 29, 29, 0.85)',
                border: '1px solid rgba(239, 68, 68, 0.7)',
                color: '#fecaca',
                fontSize: 12,
                fontWeight: 600,
                padding: '5px 12px',
                borderRadius: 999,
                zIndex: 20,
              }}
            >
              <span
                className="rec-dot"
                style={{ width: 8, height: 8, borderRadius: '50%', background: '#ef4444', display: 'inline-block' }}
              />
              <span>正在录制当前 3D 视角 · {recordingSec.toFixed(1)}s</span>
            </div>
          )}

          <PlaybackDock
            exercise={activeExercise}
            isPlaying={isPlaying}
            progress={progress}
            amplitude={amplitude}
            speed={speed}
            onTogglePlay={handleTogglePlay}
            onScrub={handleScrub}
            onChangeAmplitude={handleChangeAmplitude}
            onChangeSpeed={setSpeed}
            onJumpKeyframe={handleJumpKeyframe}
          />
        </main>

        {/* Right Sidebar: Posture / Fault & Direct Joint Controls */}
        <JointControlsPanel
          activeExercise={activeExercise}
          pose={pose}
          jointOffsets={jointOffsets}
          modifiers={modifiers}
          telemetry={telemetry}
          selectedJoint={selectedJoint}
          symmetry={symmetry}
          jointEditMode={jointEditMode}
          onChangeJointEditMode={handleChangeJointEditMode}
          onToggleSymmetry={() => setSymmetry((s) => !s)}
          onChangeModifier={handleChangeModifier}
          onApplyFaultPreset={handleApplyFaultPreset}
          onResetModifiers={handleResetModifiers}
          onChangeAngle={handleChangeAngle}
          onResetPoseOrOffsets={handleResetPoseOrOffsets}
          onSelectJoint={setSelectedJoint}
        />
      </div>

      <VideoExportModal
        open={exportModalOpen}
        exerciseName={activeExercise.name}
        cycleDurationSec={cycleDurationSec}
        onClose={() => setExportModalOpen(false)}
        onStartRecord={handleStartRecord}
      />

      {toast && (
        <div
          style={{
            position: 'fixed',
            bottom: 114,
            left: '50%',
            transform: 'translateX(-50%)',
            background: toast.tone === 'error' ? 'rgba(127, 29, 29, 0.95)' : 'rgba(15, 23, 42, 0.95)',
            border:
              toast.tone === 'error'
                ? '1px solid rgba(239, 68, 68, 0.65)'
                : '1px solid rgba(56, 189, 248, 0.5)',
            color: '#f8fafc',
            fontSize: 12.5,
            padding: '8px 16px',
            borderRadius: 9,
            boxShadow: '0 10px 28px rgba(0, 0, 0, 0.5)',
            zIndex: 60,
          }}
        >
          {toast.text}
        </div>
      )}
    </div>
  );
}

function readInitialStudioMode(): 'compare' | 'realtime' | 'h3' | 'legacy' {
  if (typeof window === 'undefined') return 'compare';
  const tab = new URLSearchParams(window.location.search).get('tab');
  if (tab === 'h3' || tab === 'legacy' || tab === 'compare' || tab === 'realtime') {
    return tab;
  }
  return 'compare';
}

export function App() {
  const [studioMode, setStudioMode] = useState<'compare' | 'realtime' | 'h3' | 'legacy'>(readInitialStudioMode);

  const handleChangeStudioMode = useCallback((mode: 'compare' | 'realtime' | 'h3' | 'legacy') => {
    setStudioMode(mode);
    if (typeof window !== 'undefined') {
      const url = new URL(window.location.href);
      if (mode === 'compare') {
        url.searchParams.delete('tab');
      } else {
        url.searchParams.set('tab', mode);
      }
      window.history.replaceState(null, '', url.toString());
    }
  }, []);

  if (studioMode === 'legacy') {
    return <LegacySkeletonStudio studioMode={studioMode} onChangeStudioMode={handleChangeStudioMode} />;
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', width: '100vw', height: '100vh', overflow: 'hidden' }}>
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
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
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
            <div>
              <div style={{ fontSize: 13.5, fontWeight: 700, letterSpacing: '0.02em', lineHeight: 1.1 }}>
                OsteoFit 3D
              </div>
              <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>生物力学双引擎对比台</div>
            </div>
          </div>

          <div style={{ width: 1, height: 22, background: 'var(--border-subtle)' }} />

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 2,
              background: 'rgba(24, 33, 50, 0.85)',
              padding: 3,
              borderRadius: 8,
              border: '1px solid var(--border-subtle)',
            }}
          >
            <button
              onClick={() => handleChangeStudioMode('compare')}
              style={{
                border: 'none',
                padding: '4px 10px',
                borderRadius: 6,
                fontSize: 11.5,
                fontWeight: studioMode === 'compare' ? 600 : 400,
                background: studioMode === 'compare' ? 'rgba(56, 189, 248, 0.22)' : 'transparent',
                color: studioMode === 'compare' ? '#7dd3fc' : '#94a3b8',
                cursor: 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              方案1 (OpenSim) vs 方案3 (Meta MHR)
            </button>
            <button
              onClick={() => handleChangeStudioMode('realtime')}
              style={{
                border: 'none',
                padding: '4px 10px',
                borderRadius: 6,
                fontSize: 11.5,
                fontWeight: studioMode === 'realtime' ? 600 : 500,
                background: studioMode === 'realtime' ? 'rgba(245, 158, 11, 0.24)' : 'transparent',
                color: studioMode === 'realtime' ? '#fde68a' : '#cbd5e1',
                cursor: 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              实时真人 3DGS (路线1 · LHM++)
            </button>
            <button
              onClick={() => handleChangeStudioMode('h3')}
              style={{
                border: 'none',
                padding: '4px 10px',
                borderRadius: 6,
                fontSize: 11.5,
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
              onClick={() => handleChangeStudioMode('legacy')}
              style={{
                border: 'none',
                padding: '4px 10px',
                borderRadius: 6,
                fontSize: 11.5,
                fontWeight: 400,
                background: 'transparent',
                color: '#94a3b8',
                cursor: 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              原 CT 242骨工作台
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span
            style={{
              fontSize: 11,
              padding: '3px 9px',
              borderRadius: 999,
              background: 'rgba(16, 185, 129, 0.14)',
              border: '1px solid rgba(16, 185, 129, 0.35)',
              color: '#6ee7b7',
              whiteSpace: 'nowrap',
            }}
          >
            {studioMode === 'realtime'
              ? '路线1 · LHM++ 前馈 3DGS · 拖滑块实时调控真人动作'
              : studioMode === 'h3'
                ? 'MiniMax-H3 ref2va · V2 真实全身照驱动 + 手动错姿 + 耗时实测'
                : 'Apache 2.0 免审核 · 斯坦福实测真值对比'}
          </span>
        </div>
      </header>

      {studioMode === 'realtime' ? (
        <RealtimeAvatarStudio />
      ) : studioMode === 'h3' ? (
        <H3ShowcaseGallery />
      ) : (
        <EngineCompareStudio />
      )}
    </div>
  );
}

export default App;
