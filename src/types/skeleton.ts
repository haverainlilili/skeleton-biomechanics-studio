export type JointId =
  | 'hips'
  | 'spineLower'
  | 'spineUpper'
  | 'neck'
  | 'shoulderL'
  | 'shoulderR'
  | 'elbowL'
  | 'elbowR'
  | 'wristL'
  | 'wristR'
  | 'hipL'
  | 'hipR'
  | 'kneeL'
  | 'kneeR'
  | 'ankleL'
  | 'ankleR';

export type AxisKey = 'x' | 'y' | 'z';

export interface JointAngles {
  x: number; // Primary anatomical flexion/extension (degrees)
  y: number; // Axial rotation (degrees)
  z: number; // Abduction/adduction or lateral bend (degrees)
}

export type Pose = Record<JointId, JointAngles>;

export interface AxisMeta {
  key: AxisKey;
  label: string;
  min: number;
  max: number;
  negLabel: string;
  posLabel: string;
}

export interface JointMeta {
  id: JointId;
  name: string;
  enName: string;
  group: 'core' | 'leftArm' | 'rightArm' | 'leftLeg' | 'rightLeg';
  mirrorId?: JointId;
  axes: AxisMeta[];
}

export interface Keyframe {
  id: string;
  name: string;
  duration: number; // seconds to transition FROM previous keyframe to this one
  pose: Pose;
}

export type EquipmentType = 'none' | 'dumbbells' | 'barbell';

export type GroundMode = 'feet' | 'plank' | 'free';

export type AuthoritativeExerciseId =
  | 'squat'
  | 'deadlift'
  | 'conventional_deadlift'
  | 'pushup'
  | 'bicep_curl'
  | 'overhead_press'
  | 'lateral_raise'
  | 'lunge'
  | 'bent_row';

export interface PostureModifiers {
  spineCurveDeg: number; // -25 hyperextension/sag .. +35 rounding/butt-wink
  kneeValgusDeg: number; // -30 knee cave-in .. +25 excessive varus
  trunkLeanOffsetDeg: number; // -20 upright/lean-back .. +30 excessive forward lean
  elbowFlareDeg: number; // -25 tucked .. +45 90-deg flare
  heelLiftDeg: number; // 0 flat .. +28 heel lift
  asymmetryDeg: number; // -18 left shift .. +18 right shift
  neckPitchOffsetDeg: number; // -30 look up/crane .. +30 head drop
}

export interface FaultPreset {
  id: string;
  label: string;
  description: string;
  severity: 'good' | 'warn' | 'danger';
  modifiers: Partial<PostureModifiers>;
}

export interface BiomechanicsDiagnostic {
  label: string;
  level: 'good' | 'warn' | 'danger';
}

export interface BiomechanicsTelemetry {
  mode: 'ik' | 'fk';
  trunkLeanDeg: number;
  hipFlexDeg: number;
  kneeFlexDeg: number;
  ankleDorsiDeg: number;
  elbowFlexDeg: number;
  footLocked: boolean;
  diagnostics: BiomechanicsDiagnostic[];
}

export type MotionSourceType = 'desk-break' | 'mesh2motion' | 'uploaded' | 'custom-fk';

export type GroundContactMode = 'planted-feet' | 'plank-4pt' | 'feet' | 'all' | 'jump';

export interface MotionClipRef {
  source: MotionSourceType;
  clipName: string;
  duration: number;
  groundContact?: GroundContactMode;
}

export interface ExercisePreset {
  id: string;
  name: string;
  enName: string;
  category: '下肢' | '上肢推' | '上肢拉' | '核心' | '全部开源' | '自定义';
  description: string;
  targetMuscles: string[];
  recommendedEquipment: EquipmentType;
  groundMode: GroundMode;
  keyframes: Keyframe[];
  isCustom?: boolean;
  motionRef?: MotionClipRef;
  sourceCredit?: string;
  biomechanicsSource?: string;
  formCues?: string[];
  faultPresets?: FaultPreset[];
}

export interface VisualOptions {
  showAngles: boolean;
  showTrail: boolean;
  showCoM: boolean;
  showMuscles: boolean;
  showGrid: boolean;
  equipment: EquipmentType;
}

export type CameraPreset = 'front' | 'side' | 'back' | 'threeQuarter' | 'top';
