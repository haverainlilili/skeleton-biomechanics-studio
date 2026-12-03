export interface LocalTransformEntry {
  p: [number, number, number];
  q: [number, number, number, number];
}

export interface OpenSimFrameCoords {
  pelvisTilt: number;
  hipFlexR: number;
  hipFlexL: number;
  hipAddR: number;
  hipAddL: number;
  kneeFlexR: number;
  kneeFlexL: number;
  ankleDorsiR: number;
  ankleDorsiL: number;
  lumbarExt: number;
  armFlexR: number;
  armFlexL: number;
  elbowFlexR: number;
  elbowFlexL: number;
  proSupR: number;
}

export interface OpenSimFrame {
  t: number;
  locals: Record<string, LocalTransformEntry>;
  coords: OpenSimFrameCoords;
}

export interface OpenSimClipMetrics {
  statureM: number;
  footSlideMm: number;
  footVerticalMm: number;
  footPitchDriftDeg: number;
  minKneeFlexDeg: number;
  maxKneeFlexDeg: number;
  maxHipFlexDeg: number;
  bodyCount: number;
  dofCount: number;
}

export type ExerciseCategory = '下肢' | '上肢' | '核心与全身';

export type ExerciseType =
  | 'squat'
  | 'lunge'
  | 'hinge'
  | 'jump'
  | 'pushup'
  | 'overhead'
  | 'raise'
  | 'gait'
  | 'rotation'
  | 'other';

export interface FaultVariantEntry {
  clipId: string;
  label: string;
  enLabel?: string;
  faultTag?: string;
  dataset: string;
  trial: string;
  license: string;
}

export interface OpenSimClip {
  id: string;
  name: string;
  enName: string;
  sourceLabel: string;
  description: string;
  isWalking: boolean;
  isAirborne?: boolean;
  license?: string;
  category?: ExerciseCategory;
  exerciseType?: string;
  isFaultVariant?: boolean;
  parentClipId?: string;
  faultVariants?: FaultVariantEntry[];
  fps: number;
  duration: number;
  frameCount: number;
  metrics: OpenSimClipMetrics;
  frames: OpenSimFrame[];
}

export interface CompareClipSummary {
  id: string;
  name: string;
  enName: string;
  sourceLabel: string;
  description: string;
  duration: number;
  isWalking: boolean;
  isAirborne: boolean;
  license?: string;
  category: ExerciseCategory;
  exerciseType: string;
  frameCount: number;
  maxKneeFlexDeg: number;
  faultVariants: FaultVariantEntry[];
}

export interface OpenSimMotionBundle {
  schemaVersion: number;
  engine: string;
  modelName: string;
  license: string;
  parentMap: Record<string, string | null>;
  clips: OpenSimClip[];
}

export interface MhrMeshManifest {
  schemaVersion: number;
  lod: number;
  vertexCount: number;
  faceCount: number;
  jointCount: number;
  jointNames: string[];
  jointParents: number[];
  bodyBonePairs: [number, number][];
  keyJointIndices: Record<string, number>;
  offsets: {
    positions: { offset: number; length: number };
    normals: { offset: number; length: number };
    indices: { offset: number; length: number };
    skinIndices: { offset: number; length: number };
    skinWeights: { offset: number; length: number };
    inverseBindMatrices: { offset: number; length: number };
  };
}

export interface MhrClipMetrics {
  statureM: number;
  mpjpeMm: number;
  footSlideMm: number;
  footVerticalMm: number;
  minKneeFlexDeg: number;
  maxKneeFlexDeg: number;
  maxHipFlexDeg: number;
  jointCount: number;
  paramCount: number;
  vertexCount: number;
  faceCount: number;
  solveTimeSec: number;
}

export interface MhrFrameAngles {
  hipFlexR: number;
  hipFlexL: number;
  kneeFlexR: number;
  kneeFlexL: number;
  ankleDorsiR: number;
  ankleDorsiL: number;
  lumbarExt: number;
}

export interface MhrClipEntry {
  id: string;
  name: string;
  isFaultVariant?: boolean;
  parentClipId?: string;
  faultVariants?: FaultVariantEntry[];
  fps: number;
  duration: number;
  frameCount: number;
  byteOffset: number;
  jointCount: number;
  metrics: MhrClipMetrics;
  angles: MhrFrameAngles[];
}

export interface MhrMotionManifest {
  schemaVersion: number;
  engine: string;
  license: string;
  floatsPerJoint: number;
  clips: MhrClipEntry[];
}

export type CompareLayoutMode = 'side-by-side' | 'overlay' | 'opensim-only' | 'mhr-only';
export type MhrVisualMode = 'hybrid' | 'skeleton' | 'skin';
export type CompareCameraPreset = 'threeQuarter' | 'front' | 'side' | 'back' | 'feet';

export interface CompareFaultDeltas {
  kneeValgusDeg: number;
  lumbarFlexDeg: number;
  heelLiftDeg: number;
  trunkLeanDeg: number;
  hipShiftDeg: number;
  elbowFlareDeg: number;
  shoulderShrugDeg: number;
  dynamicCoupling: boolean;
}

export interface EffectiveFaultAngles {
  depthFactor: number;
  kneeValgusDeg: number;
  lumbarFlexDeg: number;
  heelLiftDeg: number;
  trunkLeanDeg: number;
  hipShiftDeg: number;
  elbowFlareDeg: number;
  shoulderShrugDeg: number;
  isProne: boolean;
}

export interface CompareTelemetrySnapshot {
  clipId: string;
  frameIndex: number;
  normalizedTime: number;
  opensim: OpenSimFrameCoords | null;
  mhr: MhrFrameAngles | null;
  opensimMetrics: OpenSimClipMetrics | null;
  mhrMetrics: MhrClipMetrics | null;
  effectiveFaults: EffectiveFaultAngles | null;
}

export type AutomationViewMode = 'side-by-side' | 'overlay' | 'opensim' | 'mhr';
export type AutomationCameraPreset = 'iso' | 'front' | 'side' | 'back' | 'feet';
export type AutomationMhrStyle = 'translucent' | 'skeleton' | 'solid';

export interface OsteofitCompareAutomationApi {
  isReady: () => boolean;
  setClip: (clipId: string) => void;
  setViewMode: (mode: AutomationViewMode) => void;
  setCameraPreset: (preset: AutomationCameraPreset) => void;
  setMhrStyle: (style: AutomationMhrStyle) => void;
  setOverlays: (opts: { showLabels?: boolean; showGroundRing?: boolean }) => void;
  setRealFault: (opts: { variantClipId: string | null; blend: number }) => CompareTelemetrySnapshot | null;
  setManualFaults: (patch: Partial<CompareFaultDeltas>, dynamic?: boolean) => CompareTelemetrySnapshot | null;
  setPaused: (paused: boolean) => void;
  seekNormTime: (tNorm: number) => CompareTelemetrySnapshot | null;
  getCanvasDataUrl: (mimeType?: string) => string;
  getSmplxPosePacket?: () => {
    rootPose: [number, number, number];
    bodyPose: number[];
    trans: [number, number, number];
    pelvisHeightM: number;
    footMinYM: number;
  } | null;
}

declare global {
  interface Window {
    __OSTEOFIT_COMPARE__?: OsteofitCompareAutomationApi;
  }
}
