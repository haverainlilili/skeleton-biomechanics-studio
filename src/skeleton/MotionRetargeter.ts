import * as THREE from 'three';
import { BVHLoader } from 'three/examples/jsm/loaders/BVHLoader.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  ALL_JOINT_IDS,
  createDefaultModifiers,
  createNeutralPose,
  createZeroPose,
  hasActiveOffsets,
} from '../data/joints';
import {
  BiomechanicsDiagnostic,
  BiomechanicsTelemetry,
  GroundContactMode,
  JointId,
  MotionSourceType,
  Pose,
  PostureModifiers,
} from '../types/skeleton';
import { BuiltSkeleton } from './MedicalSkeletonLoader';

const D2R = Math.PI / 180;
const R2D = 180 / Math.PI;
const UP = new THREE.Vector3(0, 1, 0);

type SourceSlot = JointId | 'spineSingle' | 'toeL' | 'toeR';

function findNode(nodes: Map<string, THREE.Object3D>, candidates: string[]): THREE.Object3D | undefined {
  for (const cand of candidates) {
    const exact = nodes.get(cand);
    if (exact) return exact;
    const lower = cand.toLowerCase();
    for (const [key, obj] of nodes.entries()) {
      const k = key.toLowerCase().replace(/^mixamorig:?/, '');
      if (k === lower) return obj;
    }
  }
  return undefined;
}

function detectBoneMap(root: THREE.Object3D): Partial<Record<SourceSlot, THREE.Object3D>> {
  const nodes = new Map<string, THREE.Object3D>();
  root.traverse((obj) => {
    if (obj.name && !nodes.has(obj.name)) {
      nodes.set(obj.name, obj);
    }
  });

  const map: Partial<Record<SourceSlot, THREE.Object3D>> = {};

  map.hips = findNode(nodes, ['hips', 'pelvis', 'hip', 'root_hips', 'bip01 pelvis']);
  const singleSpine = findNode(nodes, ['spine']);
  const spine1 = findNode(nodes, ['spine_01', 'spine1', 'lowerback']);
  const spine3 = findNode(nodes, ['spine_03', 'spine_02', 'spine2', 'chest', 'upperback']);

  if (singleSpine && !spine1 && !spine3) {
    map.spineSingle = singleSpine;
  } else {
    map.spineLower = spine1 ?? singleSpine;
    map.spineUpper = spine3 ?? findNode(nodes, ['spine_02', 'spine1']) ?? map.spineLower;
  }

  map.neck = findNode(nodes, ['neck_01', 'neck', 'head']);

  map.shoulderL = findNode(nodes, ['armL', 'upperarm_l', 'LeftArm', 'l_upperarm', 'lshoulder', 'left_arm', 'upper_arm.L']);
  map.elbowL = findNode(nodes, ['elbowL', 'lowerarm_l', 'LeftForeArm', 'l_forearm', 'lelbow', 'forearm.L']);
  map.wristL = findNode(nodes, ['handL', 'hand_l', 'LeftHand', 'l_hand', 'lwrist', 'hand.L']);

  map.shoulderR = findNode(nodes, ['armR', 'upperarm_r', 'RightArm', 'r_upperarm', 'rshoulder', 'right_arm', 'upper_arm.R']);
  map.elbowR = findNode(nodes, ['elbowR', 'lowerarm_r', 'RightForeArm', 'r_forearm', 'relbow', 'forearm.R']);
  map.wristR = findNode(nodes, ['handR', 'hand_r', 'RightHand', 'r_hand', 'rwrist', 'hand.R']);

  map.hipL = findNode(nodes, ['legL', 'thigh_l', 'LeftUpLeg', 'l_thigh', 'lhip', 'lfemur', 'thigh.L']);
  map.kneeL = findNode(nodes, ['kneeL', 'calf_l', 'LeftLeg', 'l_shin', 'lknee', 'ltibia', 'shin.L']);
  map.ankleL = findNode(nodes, ['footL', 'foot_l', 'LeftFoot', 'l_foot', 'lankle', 'foot.L']);
  map.toeL = findNode(nodes, ['ball_l', 'LeftToeBase', 'l_toe', 'toeL', 'ltoe']);

  map.hipR = findNode(nodes, ['legR', 'thigh_r', 'RightUpLeg', 'r_thigh', 'rhip', 'rfemur', 'thigh.R']);
  map.kneeR = findNode(nodes, ['kneeR', 'calf_r', 'RightLeg', 'r_shin', 'rknee', 'rtibia', 'shin.R']);
  map.ankleR = findNode(nodes, ['footR', 'foot_r', 'RightFoot', 'r_foot', 'rankle', 'foot.R']);
  map.toeR = findNode(nodes, ['ball_r', 'RightToeBase', 'r_toe', 'toeR', 'rtoe']);

  for (const k of Object.keys(map) as SourceSlot[]) {
    if (!map[k]) delete map[k];
  }
  return map;
}

// ============================================================================
// Analytic 2-Bone IK & Twist-Free Orthonormal Segment Alignment
// ============================================================================

function solveTwoBoneIK(
  start: THREE.Vector3,
  target: THREE.Vector3,
  poleDir: THREE.Vector3,
  L1: number,
  L2: number
): { mid: THREE.Vector3; end: THREE.Vector3 } {
  const axis = target.clone().sub(start);
  const rawDist = axis.length();
  const minD = Math.max(0.04, Math.abs(L1 - L2) + 0.015);
  const hardMax = L1 + L2 - 0.002;
  const softStart = hardMax * 0.965;

  let d = Math.max(minD, rawDist);
  if (d > softStart) {
    const excess = d - softStart;
    const span = hardMax - softStart;
    d = softStart + span * (1 - Math.exp(-excess / Math.max(0.004, span)));
  }
  d = Math.min(d, hardMax);

  if (rawDist < 1e-6) {
    axis.set(0, -1, 0);
  } else {
    axis.divideScalar(rawDist);
  }

  const end = start.clone().addScaledVector(axis, d);
  const along = (L1 * L1 - L2 * L2 + d * d) / (2 * d);
  const perp = Math.sqrt(Math.max(0, L1 * L1 - along * along));

  const bend = poleDir.clone().addScaledVector(axis, -poleDir.dot(axis));
  if (bend.lengthSq() < 1e-7) {
    bend.crossVectors(axis, new THREE.Vector3(1, 0, 0));
    if (bend.lengthSq() < 1e-7) bend.set(0, 0, 1);
  }
  bend.normalize();

  const mid = start
    .clone()
    .addScaledVector(axis, along)
    .addScaledVector(bend, perp);

  return { mid, end };
}

function computeSegmentWorldQuat(
  restDir: THREE.Vector3,
  restPole: THREE.Vector3,
  targetDir: THREE.Vector3,
  targetPole: THREE.Vector3
): THREE.Quaternion {
  const makeBasis = (dir: THREE.Vector3, pole: THREE.Vector3) => {
    const u = dir.clone().normalize();
    const p = pole.clone().addScaledVector(u, -pole.dot(u));
    if (p.lengthSq() < 1e-7) {
      p.crossVectors(u, new THREE.Vector3(1, 0, 0));
      if (p.lengthSq() < 1e-7) p.set(0, 0, 1);
    }
    p.normalize();
    const s = new THREE.Vector3().crossVectors(u, p).normalize();
    return { u, p, s };
  };

  const r = makeBasis(restDir, restPole);
  const t = makeBasis(targetDir, targetPole);

  const mRest = new THREE.Matrix4().makeBasis(r.u, r.p, r.s);
  const mTarget = new THREE.Matrix4().makeBasis(t.u, t.p, t.s);
  const mRot = mTarget.multiply(mRest.transpose());
  return new THREE.Quaternion().setFromRotationMatrix(mRot);
}

function setJointWorldQuat(
  joint: THREE.Group,
  parent: THREE.Object3D,
  qWorld: THREE.Quaternion
): void {
  const qParent = new THREE.Quaternion();
  parent.getWorldQuaternion(qParent);
  joint.quaternion.copy(qParent).invert().multiply(qWorld);
  joint.updateMatrixWorld(true);
}

function solveLegIKToTarget(
  built: BuiltSkeleton,
  side: 1 | -1,
  ankleTarget: THREE.Vector3,
  kneePoleDir: THREE.Vector3,
  footWorldQuat: THREE.Quaternion
): void {
  const isL = side === 1;
  const hipJoint = isL ? built.joints.hipL : built.joints.hipR;
  const kneeJoint = isL ? built.joints.kneeL : built.joints.kneeR;
  const ankleJoint = isL ? built.joints.ankleL : built.joints.ankleR;

  const L1 = isL ? built.rest.thighLenL : built.rest.thighLenR;
  const L2 = isL ? built.rest.shinLenL : built.rest.shinLenR;
  const restThigh = isL ? built.rest.restDirs.thighL : built.rest.restDirs.thighR;
  const restShin = isL ? built.rest.restDirs.shinL : built.rest.restDirs.shinR;
  const restPole = new THREE.Vector3(0, 0, 1);

  const hipPos = new THREE.Vector3();
  hipJoint.getWorldPosition(hipPos);

  const { mid: kneePos, end: clampedAnkle } = solveTwoBoneIK(
    hipPos,
    ankleTarget,
    kneePoleDir,
    L1,
    L2
  );

  const thighDir = kneePos.clone().sub(hipPos).normalize();
  const shinDir = clampedAnkle.clone().sub(kneePos).normalize();

  setJointWorldQuat(hipJoint, built.joints.hips, computeSegmentWorldQuat(restThigh, restPole, thighDir, kneePoleDir));
  setJointWorldQuat(kneeJoint, hipJoint, computeSegmentWorldQuat(restShin, restPole, shinDir, kneePoleDir));
  setJointWorldQuat(ankleJoint, kneeJoint, footWorldQuat);
}

function solveArmIK(
  built: BuiltSkeleton,
  side: 1 | -1,
  wristTarget: THREE.Vector3,
  elbowPoleDir: THREE.Vector3,
  wristWorldQuat?: THREE.Quaternion
): void {
  const isL = side === 1;
  const shoulderJoint = isL ? built.joints.shoulderL : built.joints.shoulderR;
  const elbowJoint = isL ? built.joints.elbowL : built.joints.elbowR;
  const wristJoint = isL ? built.joints.wristL : built.joints.wristR;

  const L1 = isL ? built.rest.upperArmLenL : built.rest.upperArmLenR;
  const L2 = isL ? built.rest.forearmLenL : built.rest.forearmLenR;
  const restUpper = isL ? built.rest.restDirs.upperArmL : built.rest.restDirs.upperArmR;
  const restFore = isL ? built.rest.restDirs.forearmL : built.rest.restDirs.forearmR;
  const restPole = new THREE.Vector3(0, 0, -1);

  const shoulderPos = new THREE.Vector3();
  shoulderJoint.getWorldPosition(shoulderPos);

  const { mid: elbowPos, end: clampedWrist } = solveTwoBoneIK(
    shoulderPos,
    wristTarget,
    elbowPoleDir,
    L1,
    L2
  );

  const upperDir = elbowPos.clone().sub(shoulderPos).normalize();
  const foreDir = clampedWrist.clone().sub(elbowPos).normalize();

  setJointWorldQuat(shoulderJoint, built.joints.spineUpper, computeSegmentWorldQuat(restUpper, restPole, upperDir, elbowPoleDir));
  setJointWorldQuat(elbowJoint, shoulderJoint, computeSegmentWorldQuat(restFore, restPole, foreDir, elbowPoleDir));

  if (wristWorldQuat) {
    setJointWorldQuat(wristJoint, elbowJoint, wristWorldQuat);
  } else {
    wristJoint.quaternion.identity();
    wristJoint.updateMatrixWorld(true);
  }
}

function solveArmIKToPalm(
  built: BuiltSkeleton,
  side: 1 | -1,
  palmTarget: THREE.Vector3,
  elbowPoleDir: THREE.Vector3,
  wristWorldQuat?: THREE.Quaternion
): void {
  const wristJoint = side === 1 ? built.joints.wristL : built.joints.wristR;
  const palmMarker = side === 1 ? built.markers.palmL : built.markers.palmR;

  solveArmIK(built, side, palmTarget, elbowPoleDir, wristWorldQuat);

  const wPos = new THREE.Vector3();
  const pPos = new THREE.Vector3();
  wristJoint.getWorldPosition(wPos);
  palmMarker.getWorldPosition(pPos);
  const palmOffset = pPos.sub(wPos);

  solveArmIK(built, side, palmTarget.clone().sub(palmOffset), elbowPoleDir, wristWorldQuat);
}

// ============================================================================
// Retargeter Core
// ============================================================================

function slerpExtrapolate(qStart: THREE.Quaternion, qCur: THREE.Quaternion, amp: number): THREE.Quaternion {
  if (Math.abs(amp - 1) < 0.005) return qCur.clone();
  if (amp >= 0 && amp <= 1) {
    return qStart.clone().slerp(qCur, amp);
  }
  const qRel = qCur.clone().multiply(qStart.clone().invert());
  if (qRel.w < 0) qRel.set(-qRel.x, -qRel.y, -qRel.z, -qRel.w);
  const halfAngle = Math.acos(THREE.MathUtils.clamp(qRel.w, -1, 1));
  const sinHalf = Math.sqrt(Math.max(0, 1 - qRel.w * qRel.w));
  if (sinHalf < 1e-5 || halfAngle < 1e-5) return qCur.clone();
  const axis = new THREE.Vector3(qRel.x / sinHalf, qRel.y / sinHalf, qRel.z / sinHalf).normalize();
  const scaled = new THREE.Quaternion().setFromAxisAngle(axis, halfAngle * 2 * amp);
  return scaled.multiply(qStart);
}

interface ClipFrameSample {
  rootDisp: THREE.Vector3;
  deltas: Partial<Record<SourceSlot, THREE.Quaternion>>;
}

interface ClipContactAnchors {
  anchorRootOffsetY: number;
  ankleL: THREE.Vector3;
  ankleR: THREE.Vector3;
  footYawL: number;
  footYawR: number;
  palmL: THREE.Vector3;
  palmR: THREE.Vector3;
}

interface ClipCacheEntry {
  frame0: ClipFrameSample;
  qYawStrip: THREE.Quaternion | null;
  anchors: Partial<Record<GroundContactMode, ClipContactAnchors>>;
}

export class SourceRigInstance {
  public readonly root: THREE.Object3D;
  public readonly clips: Map<string, THREE.AnimationClip> = new Map();
  private readonly mixer: THREE.AnimationMixer;
  private readonly boneMap: Partial<Record<SourceSlot, THREE.Object3D>>;
  private readonly restWorldQuat: Partial<Record<SourceSlot, THREE.Quaternion>> = {};
  private readonly restWorldPos: Partial<Record<SourceSlot, THREE.Vector3>> = {};
  private readonly qAlign: THREE.Quaternion;
  private readonly qAlignInv: THREE.Quaternion;
  private readonly srcHipHeight: number;
  private qPoseDiff: Partial<Record<JointId, THREE.Quaternion>> | null = null;
  private activeAction: THREE.AnimationAction | null = null;
  private activeClipName: string | null = null;
  private readonly clipCache: Map<string, ClipCacheEntry> = new Map();

  constructor(root: THREE.Object3D, animations: THREE.AnimationClip[]) {
    this.root = root;
    this.mixer = new THREE.AnimationMixer(root);
    for (const clip of animations) {
      this.clips.set(clip.name, clip);
    }

    root.updateMatrixWorld(true);
    this.boneMap = detectBoneMap(root);

    for (const [slot, obj] of Object.entries(this.boneMap) as [SourceSlot, THREE.Object3D | undefined][]) {
      if (!obj) continue;
      const q = new THREE.Quaternion();
      const p = new THREE.Vector3();
      obj.getWorldQuaternion(q);
      obj.getWorldPosition(p);
      this.restWorldQuat[slot] = q;
      this.restWorldPos[slot] = p;
    }

    const pHipL = this.restWorldPos.hipL ?? new THREE.Vector3(0.09, 0.9, 0);
    const pHipR = this.restWorldPos.hipR ?? new THREE.Vector3(-0.09, 0.9, 0);
    const pHips = this.restWorldPos.hips ?? new THREE.Vector3(0, 0.95, 0);
    const pNeck = this.restWorldPos.neck ?? this.restWorldPos.spineUpper ?? new THREE.Vector3(0, 1.45, 0);

    const left = pHipL.clone().sub(pHipR).normalize();
    const upHint = pNeck.clone().sub(pHips).normalize();
    const fwd = new THREE.Vector3().crossVectors(left, upHint);
    if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, 1);
    fwd.normalize();

    if (this.restWorldPos.ankleL && this.restWorldPos.toeL) {
      const footDir = this.restWorldPos.toeL.clone().sub(this.restWorldPos.ankleL);
      footDir.y = 0;
      if (footDir.lengthSq() > 1e-4 && footDir.dot(fwd) < 0) {
        fwd.negate();
      }
    }
    const up = new THREE.Vector3().crossVectors(fwd, left).normalize();
    const mSrc = new THREE.Matrix4().makeBasis(left, up, fwd);
    this.qAlign = new THREE.Quaternion().setFromRotationMatrix(mSrc.transpose());
    this.qAlignInv = this.qAlign.clone().invert();

    const ankleY = Math.min(
      this.restWorldPos.toeL?.y ?? this.restWorldPos.ankleL?.y ?? 0,
      this.restWorldPos.toeR?.y ?? this.restWorldPos.ankleR?.y ?? 0
    );
    this.srcHipHeight = Math.max(0.4, pHips.y - ankleY);
  }

  private ensurePoseDiff(built: BuiltSkeleton): Partial<Record<JointId, THREE.Quaternion>> {
    if (this.qPoseDiff) return this.qPoseDiff;

    const diff: Partial<Record<JointId, THREE.Quaternion>> = {};
    const alignDir = (fromSlot: SourceSlot, toSlot: SourceSlot): THREE.Vector3 | null => {
      const a = this.restWorldPos[fromSlot];
      const b = this.restWorldPos[toSlot];
      if (!a || !b) return null;
      const v = b.clone().sub(a).applyQuaternion(this.qAlign);
      return v.lengthSq() > 1e-6 ? v.normalize() : null;
    };

    const setSegDiff = (joint: JointId, srcFrom: SourceSlot, srcTo: SourceSlot, dstDir: THREE.Vector3) => {
      const srcDir = alignDir(srcFrom, srcTo);
      if (!srcDir) {
        diff[joint] = new THREE.Quaternion();
        return;
      }
      diff[joint] = new THREE.Quaternion().setFromUnitVectors(dstDir, srcDir);
    };

    setSegDiff('shoulderL', 'shoulderL', 'elbowL', built.rest.restDirs.upperArmL);
    setSegDiff('elbowL', 'elbowL', 'wristL', built.rest.restDirs.forearmL);
    diff.wristL = diff.elbowL?.clone() ?? new THREE.Quaternion();

    setSegDiff('shoulderR', 'shoulderR', 'elbowR', built.rest.restDirs.upperArmR);
    setSegDiff('elbowR', 'elbowR', 'wristR', built.rest.restDirs.forearmR);
    diff.wristR = diff.elbowR?.clone() ?? new THREE.Quaternion();

    setSegDiff('hipL', 'hipL', 'kneeL', built.rest.restDirs.thighL);
    setSegDiff('kneeL', 'kneeL', 'ankleL', built.rest.restDirs.shinL);

    setSegDiff('hipR', 'hipR', 'kneeR', built.rest.restDirs.thighR);
    setSegDiff('kneeR', 'kneeR', 'ankleR', built.rest.restDirs.shinR);

    this.qPoseDiff = diff;
    return diff;
  }

  private sampleAtTime(clip: THREE.AnimationClip, timeSec: number): ClipFrameSample {
    if (this.activeClipName !== clip.name) {
      if (this.activeAction) {
        this.activeAction.stop();
      }
      const action = this.mixer.clipAction(clip);
      action.reset().play();
      this.activeAction = action;
      this.activeClipName = clip.name;
    }

    this.mixer.setTime(THREE.MathUtils.clamp(timeSec, 0, Math.max(0.001, clip.duration - 0.0001)));
    this.root.updateMatrixWorld(true);

    const deltas: Partial<Record<SourceSlot, THREE.Quaternion>> = {};
    const qCur = new THREE.Quaternion();

    for (const [slot, obj] of Object.entries(this.boneMap) as [SourceSlot, THREE.Object3D | undefined][]) {
      if (!obj) continue;
      const qRest = this.restWorldQuat[slot];
      if (!qRest) continue;
      obj.getWorldQuaternion(qCur);
      deltas[slot] = this.qAlign
        .clone()
        .multiply(qCur)
        .multiply(qRest.clone().invert())
        .multiply(this.qAlignInv);
    }

    const rootDisp = new THREE.Vector3();
    if (this.boneMap.hips && this.restWorldPos.hips) {
      const pCur = new THREE.Vector3();
      this.boneMap.hips.getWorldPosition(pCur);
      rootDisp.copy(pCur).sub(this.restWorldPos.hips).applyQuaternion(this.qAlign);
    }

    return { rootDisp, deltas };
  }

  private ensureClipCache(clip: THREE.AnimationClip): ClipCacheEntry {
    const existing = this.clipCache.get(clip.name);
    if (existing) return existing;

    const frame0 = this.sampleAtTime(clip, 0);
    const frameMid = this.sampleAtTime(clip, clip.duration * 0.5);

    // Detect static gallery camera yaw baked onto upright standing clips (e.g. Desk-Break -70°/-50°)
    let qYawStrip: THREE.Quaternion | null = null;
    const qH0 = frame0.deltas.hips;
    const qHM = frameMid.deltas.hips;
    if (qH0 && qHM) {
      const up0 = new THREE.Vector3(0, 1, 0).applyQuaternion(qH0);
      const upM = new THREE.Vector3(0, 1, 0).applyQuaternion(qHM);
      if (up0.y > 0.65 && upM.y > 0.65) {
        const fwd0 = new THREE.Vector3(0, 0, 1).applyQuaternion(qH0);
        const fwdM = new THREE.Vector3(0, 0, 1).applyQuaternion(qHM);
        const yaw0 = Math.atan2(fwd0.x, fwd0.z);
        const yawM = Math.atan2(fwdM.x, fwdM.z);
        let diff = Math.abs(yawM - yaw0);
        if (diff > Math.PI) diff = Math.PI * 2 - diff;
        if (Math.abs(yaw0) > 8 * D2R && diff < 15 * D2R) {
          qYawStrip = new THREE.Quaternion().setFromAxisAngle(UP, -yaw0);
        }
      }
    }

    const entry: ClipCacheEntry = {
      frame0: qYawStrip ? this.applyYawStrip(frame0, qYawStrip) : frame0,
      qYawStrip,
      anchors: {},
    };
    this.clipCache.set(clip.name, entry);
    return entry;
  }

  private applyYawStrip(sample: ClipFrameSample, qYawStrip: THREE.Quaternion): ClipFrameSample {
    const qInv = qYawStrip.clone().invert();
    const deltas: Partial<Record<SourceSlot, THREE.Quaternion>> = {};
    for (const [slot, q] of Object.entries(sample.deltas) as [SourceSlot, THREE.Quaternion][]) {
      if (q) {
        deltas[slot] = qYawStrip.clone().multiply(q).multiply(qInv);
      }
    }
    return {
      rootDisp: sample.rootDisp.clone().applyQuaternion(qYawStrip),
      deltas,
    };
  }

  /** Apply Stage 1 FK Retargeting onto BuiltSkeleton (without modifiers/offsets) */
  private applyStage1FK(
    built: BuiltSkeleton,
    sample: ClipFrameSample,
    frame0: ClipFrameSample,
    amp: number
  ): void {
    const poseDiff = this.ensurePoseDiff(built);

    const getDelta = (slot: SourceSlot): THREE.Quaternion => {
      const qC = sample.deltas[slot];
      if (!qC) return new THREE.Quaternion();
      if (Math.abs(amp - 1) < 0.005) return qC;
      const q0 = frame0.deltas[slot] ?? new THREE.Quaternion();
      return slerpExtrapolate(q0, qC, amp);
    };

    const rootDisp = sample.rootDisp.clone();
    if (Math.abs(amp - 1) >= 0.005) {
      rootDisp.copy(frame0.rootDisp).lerp(sample.rootDisp, amp);
    }

    built.root.position.set(0, 0, 0);
    built.root.rotation.set(0, 0, 0);
    const scaleRoot = built.rest.pivots.hips.y / this.srcHipHeight;
    built.joints.hips.position
      .copy(built.rest.pivots.hips)
      .addScaledVector(rootDisp, scaleRoot);
    built.root.updateMatrixWorld(true);

    const qHips = getDelta('hips');
    built.joints.hips.quaternion.copy(qHips);
    built.joints.hips.updateMatrixWorld(true);

    if (this.boneMap.spineSingle) {
      const qSpineWorld = getDelta('spineSingle');
      const qLocal = qHips.clone().invert().multiply(qSpineWorld);
      const id = new THREE.Quaternion();
      built.joints.spineLower.quaternion.copy(id).slerp(qLocal, 0.48);
      built.joints.spineLower.updateMatrixWorld(true);
      built.joints.spineUpper.quaternion.copy(id).slerp(qLocal, 0.52);
      built.joints.spineUpper.updateMatrixWorld(true);
    } else {
      setJointWorldQuat(built.joints.spineLower, built.joints.hips, getDelta('spineLower'));
      setJointWorldQuat(built.joints.spineUpper, built.joints.spineLower, getDelta('spineUpper'));
    }

    setJointWorldQuat(built.joints.neck, built.joints.spineUpper, getDelta('neck'));

    const applyLimb = (slot: JointId, parent: THREE.Object3D) => {
      const qDelta = getDelta(slot);
      const qDiff = poseDiff[slot];
      const qTarget = qDiff ? qDelta.clone().multiply(qDiff) : qDelta;
      setJointWorldQuat(built.joints[slot], parent, qTarget);
    };

    applyLimb('shoulderL', built.joints.spineUpper);
    applyLimb('elbowL', built.joints.shoulderL);
    applyLimb('wristL', built.joints.elbowL);

    applyLimb('shoulderR', built.joints.spineUpper);
    applyLimb('elbowR', built.joints.shoulderR);
    applyLimb('wristR', built.joints.elbowR);

    applyLimb('hipL', built.joints.hips);
    applyLimb('kneeL', built.joints.hipL);
    applyLimb('ankleL', built.joints.kneeL);

    applyLimb('hipR', built.joints.hips);
    applyLimb('kneeR', built.joints.hipR);
    applyLimb('ankleR', built.joints.kneeR);
  }

  private ensureClipAnchors(
    built: BuiltSkeleton,
    clip: THREE.AnimationClip,
    cache: ClipCacheEntry,
    mode: GroundContactMode
  ): ClipContactAnchors {
    const existing = cache.anchors[mode];
    if (existing) return existing;

    // Solve neutral frame 0 to capture exact BodyParts3D contact targets
    this.applyStage1FK(built, cache.frame0, cache.frame0, 1.0);
    built.root.updateMatrixWorld(true);

    const v = new THREE.Vector3();
    let minY = Infinity;
    const markersToSnap =
      mode === 'plank-4pt'
        ? [built.markers.palmL, built.markers.palmR, built.markers.toeL, built.markers.toeR]
        : [
            built.markers.heelL,
            built.markers.toeL,
            built.markers.heelR,
            built.markers.toeR,
            built.joints.hips,
            built.joints.spineUpper,
          ];
    for (const m of markersToSnap) {
      m.getWorldPosition(v);
      if (v.y < minY) minY = v.y;
    }
    const anchorRootOffsetY = Number.isFinite(minY) ? -minY : 0;
    built.root.position.y = anchorRootOffsetY;
    built.root.updateMatrixWorld(true);

    const ankL = built.joints.ankleL.getWorldPosition(new THREE.Vector3());
    const ankR = built.joints.ankleR.getWorldPosition(new THREE.Vector3());
    const heelL = built.markers.heelL.getWorldPosition(new THREE.Vector3());
    const toeL = built.markers.toeL.getWorldPosition(new THREE.Vector3());
    const heelR = built.markers.heelR.getWorldPosition(new THREE.Vector3());
    const toeR = built.markers.toeR.getWorldPosition(new THREE.Vector3());
    const palmL = built.markers.palmL.getWorldPosition(new THREE.Vector3());
    const palmR = built.markers.palmR.getWorldPosition(new THREE.Vector3());

    const fwdL = toeL.clone().sub(heelL);
    const fwdR = toeR.clone().sub(heelR);
    const footYawL = Math.hypot(fwdL.x, fwdL.z) > 1e-4 ? Math.atan2(fwdL.x, fwdL.z) : 0;
    const footYawR = Math.hypot(fwdR.x, fwdR.z) > 1e-4 ? Math.atan2(fwdR.x, fwdR.z) : 0;

    if (mode === 'plank-4pt') {
      // Lock palms flat on floor (y=0.022m) and toes flush at y=0
      palmL.y = 0.022;
      palmR.y = 0.022;
      ankL.y -= toeL.y;
      ankR.y -= toeR.y;
    } else {
      // Calibrate each foot so its lowest sole point sits flush at y=0
      ankL.y -= Math.min(heelL.y, toeL.y);
      ankR.y -= Math.min(heelR.y, toeR.y);
    }

    const anchors: ClipContactAnchors = {
      anchorRootOffsetY,
      ankleL: ankL,
      ankleR: ankR,
      footYawL,
      footYawR,
      palmL,
      palmR,
    };
    cache.anchors[mode] = anchors;
    return anchors;
  }

  public evaluateToSkeleton(
    built: BuiltSkeleton,
    clipName: string,
    phase: number,
    amplitude: number,
    groundContact: GroundContactMode,
    barbellActive: boolean,
    modifiers: PostureModifiers,
    jointOffsets: Pose
  ): { pose: Pose; telemetry: BiomechanicsTelemetry } {
    const clip = this.clips.get(clipName) ?? this.clips.values().next().value;
    if (!clip) {
      return {
        pose: createNeutralPose(),
        telemetry: {
          mode: 'ik',
          trunkLeanDeg: 0,
          hipFlexDeg: 0,
          kneeFlexDeg: 0,
          ankleDorsiDeg: 0,
          elbowFlexDeg: 0,
          footLocked: true,
          diagnostics: buildDiagnostics(modifiers),
        },
      };
    }

    const cache = this.ensureClipCache(clip);
    const amp = THREE.MathUtils.clamp(amplitude, 0.2, 1.4);

    // Ensure contact anchors are calibrated BEFORE mutating current pose if needed
    const anchors =
      groundContact === 'planted-feet' || groundContact === 'plank-4pt'
        ? this.ensureClipAnchors(built, clip, cache, groundContact)
        : null;

    const wrappedPhase = ((phase % 1) + 1) % 1;
    let cur = this.sampleAtTime(clip, wrappedPhase * clip.duration);
    if (cache.qYawStrip) {
      cur = this.applyYawStrip(cur, cache.qYawStrip);
    }

    // 1. Stage 1: Retarget full skeleton with yaw-normalization + amplitude scaling
    this.applyStage1FK(built, cur, cache.frame0, amp);
    if (anchors) {
      built.root.position.y = anchors.anchorRootOffsetY;
      built.root.updateMatrixWorld(true);
    }

    // Capture Stage 1 limb midpoints (for natural knee/elbow pole blending before Stage 2 overwrites limbs)
    const s1HipL = built.joints.hipL.getWorldPosition(new THREE.Vector3());
    const s1KneeL = built.joints.kneeL.getWorldPosition(new THREE.Vector3());
    const s1AnkleL = built.joints.ankleL.getWorldPosition(new THREE.Vector3());
    const s1HipR = built.joints.hipR.getWorldPosition(new THREE.Vector3());
    const s1KneeR = built.joints.kneeR.getWorldPosition(new THREE.Vector3());
    const s1AnkleR = built.joints.ankleR.getWorldPosition(new THREE.Vector3());
    const s1ShL = built.joints.shoulderL.getWorldPosition(new THREE.Vector3());
    const s1ElbL = built.joints.elbowL.getWorldPosition(new THREE.Vector3());
    const s1WriL = built.joints.wristL.getWorldPosition(new THREE.Vector3());
    const s1ShR = built.joints.shoulderR.getWorldPosition(new THREE.Vector3());
    const s1ElbR = built.joints.elbowR.getWorldPosition(new THREE.Vector3());
    const s1WriR = built.joints.wristR.getWorldPosition(new THREE.Vector3());

    // 2. Apply upper-body & trunk fault modifiers
    const isContactLocked = groundContact === 'planted-feet' || groundContact === 'plank-4pt';
    if (isContactLocked) {
      applyUpperBodyModifiers(built, modifiers, groundContact === 'plank-4pt');
      built.root.updateMatrixWorld(true);
    } else {
      applyModifiersOverlay(built, modifiers);
      built.root.updateMatrixWorld(true);
    }

    // 3. Stage 2: Contact-Preserving Analytic 2-Bone IK
    if (groundContact === 'planted-feet' && anchors) {
      // Snap root vertical frame once based on anchors vs frame0 hips height
      const snapToAnchorFloor = () => {
        const curHipL = built.joints.hipL.getWorldPosition(new THREE.Vector3());
        const curHipR = built.joints.hipR.getWorldPosition(new THREE.Vector3());
        // Keep floor plane at y = 0 directly (anchors are already calibrated to y = 0)
        // Only adjust if Stage 1 hips dropped relative to frame0 (already encoded in rootDisp!)
        void curHipL;
        void curHipR;
      };
      snapToAnchorFloor();

      const liftRad = Math.max(0, modifiers.heelLiftDeg) * D2R;
      const liftY = Math.sin(liftRad) * 0.14;
      const liftZ = (1 - Math.cos(liftRad)) * 0.11;

      const solvePlantedLeg = (
        side: 1 | -1,
        lockedAnkle: THREE.Vector3,
        footYaw: number,
        s1H: THREE.Vector3,
        s1K: THREE.Vector3,
        s1A: THREE.Vector3
      ) => {
        const footFwd = new THREE.Vector3(Math.sin(footYaw), 0, Math.cos(footYaw));
        const midHA = s1H.clone().lerp(s1A, 0.5);
        const s1Bend = s1K.clone().sub(midHA);
        s1Bend.y = 0;

        let pole = footFwd.clone();
        if (s1Bend.lengthSq() > 0.0016) {
          pole = footFwd.clone().multiplyScalar(0.35).addScaledVector(s1Bend.normalize(), 0.65).normalize();
        }
        pole.y = 0.14;
        pole.normalize();

        // Apply knee valgus/varus fault modifier directly to knee pole!
        if (Math.abs(modifiers.kneeValgusDeg) > 0.2) {
          pole.applyAxisAngle(UP, side * modifiers.kneeValgusDeg * D2R);
        }

        const targetAnkle = lockedAnkle.clone();
        targetAnkle.y += liftY;
        targetAnkle.addScaledVector(footFwd, liftZ);

        const footQ = new THREE.Quaternion().setFromEuler(
          new THREE.Euler(liftRad, footYaw, 0, 'YXZ')
        );
        solveLegIKToTarget(built, side, targetAnkle, pole, footQ);
      };

      solvePlantedLeg(1, anchors.ankleL, anchors.footYawL, s1HipL, s1KneeL, s1AnkleL);
      solvePlantedLeg(-1, anchors.ankleR, anchors.footYawR, s1HipR, s1KneeR, s1AnkleR);
    } else if (groundContact === 'plank-4pt' && anchors) {
      // Keep body elevated cleanly relative to locked floor hands & toes
      const toeFootQ = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 74 * D2R);
      const kneePoleL = new THREE.Vector3(0, -1, 0.25).normalize();
      const kneePoleR = new THREE.Vector3(0, -1, 0.25).normalize();
      if (Math.abs(modifiers.kneeValgusDeg) > 0.2) {
        kneePoleL.applyAxisAngle(new THREE.Vector3(0, 0, 1), modifiers.kneeValgusDeg * D2R);
        kneePoleR.applyAxisAngle(new THREE.Vector3(0, 0, 1), -modifiers.kneeValgusDeg * D2R);
      }
      solveLegIKToTarget(built, 1, anchors.ankleL, kneePoleL, toeFootQ);
      solveLegIKToTarget(built, -1, anchors.ankleR, kneePoleR, toeFootQ);

      // Lock both palms flat on floor with natural elbow pole + flare modifier
      const flareRad = THREE.MathUtils.clamp((45 + modifiers.elbowFlareDeg) * D2R, 15 * D2R, 88 * D2R);
      for (const [side, palmTarget, s1S, s1E, s1W] of [
        [1, anchors.palmL, s1ShL, s1ElbL, s1WriL] as const,
        [-1, anchors.palmR, s1ShR, s1ElbR, s1WriR] as const,
      ]) {
        const midSW = s1S.clone().lerp(s1W, 0.5);
        const s1ElbDir = s1E.clone().sub(midSW);
        const basePole = new THREE.Vector3(side * Math.sin(flareRad), 0.48, -Math.cos(flareRad)).normalize();
        const pole =
          Math.abs(modifiers.elbowFlareDeg) < 2 && s1ElbDir.lengthSq() > 0.002
            ? basePole.clone().multiplyScalar(0.4).addScaledVector(s1ElbDir.normalize(), 0.6).normalize()
            : basePole;

        const wristQ = computeSegmentWorldQuat(
          new THREE.Vector3(0, -1, 0),
          new THREE.Vector3(-side, 0, 0),
          new THREE.Vector3(0, 0, 1),
          new THREE.Vector3(0, -1, 0)
        );
        solveArmIKToPalm(built, side, palmTarget, pole, wristQ);
      }
    }

    // 4. Live Single-Joint Additive Offsets
    const hadOffsets = hasActiveOffsets(jointOffsets);
    if (hadOffsets) {
      applyJointOffsets(built, jointOffsets);
    }

    // 5. Update Patellae tracking knee flexion
    const kneeEulerL = new THREE.Euler().setFromQuaternion(built.joints.kneeL.quaternion, 'XYZ');
    const kneeEulerR = new THREE.Euler().setFromQuaternion(built.joints.kneeR.quaternion, 'XYZ');
    built.patellaL.rotation.set(Math.max(0, kneeEulerL.x * R2D) * 0.45 * D2R, 0, 0);
    built.patellaR.rotation.set(Math.max(0, kneeEulerR.x * R2D) * 0.45 * D2R, 0, 0);

    // 6. Ground Contact Guard
    built.root.updateMatrixWorld(true);
    const v = new THREE.Vector3();
    let minY = Infinity;
    const footMarkers = [
      built.markers.heelL,
      built.markers.toeL,
      built.markers.heelR,
      built.markers.toeR,
    ];
    const allMarkers = [
      ...footMarkers,
      built.markers.palmL,
      built.markers.palmR,
      built.joints.hips,
      built.joints.kneeL,
      built.joints.kneeR,
      built.joints.spineUpper,
    ];

    if (isContactLocked) {
      // Stage 2 IK already pinned feet/hands to y=0; only push up if manual offsets dip below floor
      for (const m of allMarkers) {
        m.getWorldPosition(v);
        if (v.y < minY) minY = v.y;
      }
      if (Number.isFinite(minY) && minY < -0.004) {
        built.root.position.y -= minY;
        built.root.updateMatrixWorld(true);
      }
    } else {
      const checkList = groundContact === 'all' ? allMarkers : footMarkers;
      for (const m of checkList) {
        m.getWorldPosition(v);
        if (v.y < minY) minY = v.y;
      }
      if (Number.isFinite(minY)) {
        if (groundContact === 'jump') {
          if (minY < 0) built.root.position.y -= minY;
        } else {
          built.root.position.y -= minY;
        }
        built.root.updateMatrixWorld(true);
      }
    }

    // 7. Barbell alignment
    if (barbellActive) {
      const posL = built.markers.palmL.getWorldPosition(new THREE.Vector3());
      const posR = built.markers.palmR.getWorldPosition(new THREE.Vector3());
      built.barbell.position.lerpVectors(posL, posR, 0.5);
      const axis = posL.clone().sub(posR);
      if (axis.lengthSq() > 1e-5) {
        axis.normalize();
        built.barbell.quaternion.setFromUnitVectors(new THREE.Vector3(1, 0, 0), axis);
      }
      built.barbell.updateMatrixWorld(true);
    }

    // 8. Extract FK-equivalent Pose & Biomechanics Telemetry
    const pose = extractPoseFromBuilt(built);
    const trunkLeanDeg = Math.round(pose.hips.x + pose.spineLower.x + pose.spineUpper.x);
    const hipFlexDeg = Math.round(pose.hipL.x);
    const kneeFlexDeg = Math.round(pose.kneeL.x);
    const ankleDorsiDeg = Math.round(pose.ankleL.x);
    const elbowFlexDeg = Math.round(pose.elbowL.x);

    return {
      pose,
      telemetry: {
        mode: 'ik',
        trunkLeanDeg,
        hipFlexDeg,
        kneeFlexDeg,
        ankleDorsiDeg,
        elbowFlexDeg,
        footLocked:
          (groundContact === 'planted-feet' || groundContact === 'plank-4pt' || groundContact === 'feet') &&
          modifiers.heelLiftDeg < 8,
        diagnostics: buildDiagnostics(modifiers),
      },
    };
  }
}

function applyUpperBodyModifiers(
  built: BuiltSkeleton,
  m: PostureModifiers,
  isPlank: boolean
): void {
  const j = built.joints;

  if (Math.abs(m.trunkLeanOffsetDeg) > 0.2 || Math.abs(m.asymmetryDeg) > 0.2) {
    const tiltZ = (m.asymmetryDeg / 18) * 8;
    const q = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(m.trunkLeanOffsetDeg * D2R, 0, -tiltZ * D2R, 'YXZ')
    );
    j.hips.quaternion.multiply(q);
    j.hips.position.x += (m.asymmetryDeg / 18) * 0.035;
    if (isPlank) {
      j.hips.position.y += Math.max(0, -m.trunkLeanOffsetDeg) * 0.007;
    }
  }

  if (Math.abs(m.spineCurveDeg) > 0.2) {
    j.spineLower.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(m.spineCurveDeg * 0.6 * D2R, 0, 0, 'YXZ'))
    );
    j.spineUpper.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(m.spineCurveDeg * 0.4 * D2R, 0, 0, 'YXZ'))
    );
  }

  if (Math.abs(m.neckPitchOffsetDeg) > 0.2) {
    j.neck.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(m.neckPitchOffsetDeg * D2R, 0, 0, 'YXZ'))
    );
  }

  if (!isPlank && (Math.abs(m.elbowFlareDeg) > 0.2 || Math.abs(m.asymmetryDeg) > 0.2)) {
    const flare = m.elbowFlareDeg * D2R;
    const asym = (m.asymmetryDeg / 18) * 14 * D2R;
    j.shoulderL.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, -flare * 0.35, flare * 0.8 + asym, 'XZY'))
    );
    j.shoulderR.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, flare * 0.35, -flare * 0.8 + asym, 'XZY'))
    );
  }
}

function applyModifiersOverlay(built: BuiltSkeleton, m: PostureModifiers): void {
  const j = built.joints;
  applyUpperBodyModifiers(built, m, false);

  if (Math.abs(m.kneeValgusDeg) > 0.2) {
    const valgusRad = m.kneeValgusDeg * D2R;
    j.hipL.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, valgusRad * 0.45, valgusRad * 0.55, 'XZY'))
    );
    j.hipR.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, -valgusRad * 0.45, -valgusRad * 0.55, 'XZY'))
    );
    j.kneeL.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, -valgusRad * 0.35, 'XYZ'))
    );
    j.kneeR.quaternion.multiply(
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, valgusRad * 0.35, 'XYZ'))
    );
  }

  if (Math.abs(m.heelLiftDeg) > 0.2) {
    const liftRad = -Math.max(0, m.heelLiftDeg) * D2R;
    j.ankleL.quaternion.multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(liftRad, 0, 0, 'XZY')));
    j.ankleR.quaternion.multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(liftRad, 0, 0, 'XZY')));
  }
}

export function applyJointOffsets(built: BuiltSkeleton, offsets: Pose): void {
  for (const id of ALL_JOINT_IDS) {
    const o = offsets[id];
    if (Math.abs(o.x) < 0.05 && Math.abs(o.y) < 0.05 && Math.abs(o.z) < 0.05) continue;

    let euler: THREE.Euler;
    switch (id) {
      case 'hips':
      case 'spineLower':
      case 'spineUpper':
      case 'neck':
        euler = new THREE.Euler(o.x * D2R, o.y * D2R, -o.z * D2R, 'YXZ');
        break;
      case 'shoulderL':
      case 'hipL':
        euler = new THREE.Euler(-o.x * D2R, o.y * D2R, o.z * D2R, 'XZY');
        break;
      case 'shoulderR':
      case 'hipR':
        euler = new THREE.Euler(-o.x * D2R, -o.y * D2R, -o.z * D2R, 'XZY');
        break;
      case 'elbowL':
        euler = new THREE.Euler(-o.x * D2R, o.y * D2R, 0, 'XYZ');
        break;
      case 'elbowR':
        euler = new THREE.Euler(-o.x * D2R, -o.y * D2R, 0, 'XYZ');
        break;
      case 'wristL':
        euler = new THREE.Euler(-o.x * D2R, 0, -o.z * D2R, 'XYZ');
        break;
      case 'wristR':
        euler = new THREE.Euler(-o.x * D2R, 0, o.z * D2R, 'XYZ');
        break;
      case 'kneeL':
      case 'kneeR':
        euler = new THREE.Euler(o.x * D2R, 0, 0, 'XYZ');
        break;
      case 'ankleL':
        euler = new THREE.Euler(-o.x * D2R, 0, -o.z * D2R, 'XZY');
        break;
      case 'ankleR':
        euler = new THREE.Euler(-o.x * D2R, 0, o.z * D2R, 'XZY');
        break;
    }
    built.joints[id].quaternion.multiply(new THREE.Quaternion().setFromEuler(euler));
  }
}

function extractPoseFromBuilt(built: BuiltSkeleton): Pose {
  const pose = createNeutralPose();
  const clamp = THREE.MathUtils.clamp;
  const readEuler = (q: THREE.Quaternion, order: THREE.EulerOrder) =>
    new THREE.Euler().setFromQuaternion(q, order);

  const eHips = readEuler(built.joints.hips.quaternion, 'YXZ');
  pose.hips = {
    x: clamp(Math.round(eHips.x * R2D), -30, 105),
    y: clamp(Math.round(eHips.y * R2D), -90, 90),
    z: clamp(Math.round(-eHips.z * R2D), -45, 45),
  };

  const eSl = readEuler(built.joints.spineLower.quaternion, 'YXZ');
  pose.spineLower = {
    x: clamp(Math.round(eSl.x * R2D), -35, 60),
    y: clamp(Math.round(eSl.y * R2D), -35, 35),
    z: clamp(Math.round(-eSl.z * R2D), -35, 35),
  };

  const eSu = readEuler(built.joints.spineUpper.quaternion, 'YXZ');
  pose.spineUpper = {
    x: clamp(Math.round(eSu.x * R2D), -25, 40),
    y: clamp(Math.round(eSu.y * R2D), -40, 40),
    z: clamp(Math.round(-eSu.z * R2D), -30, 30),
  };

  const eNk = readEuler(built.joints.neck.quaternion, 'YXZ');
  pose.neck = {
    x: clamp(Math.round(eNk.x * R2D), -50, 55),
    y: clamp(Math.round(eNk.y * R2D), -70, 70),
    z: clamp(Math.round(-eNk.z * R2D), -35, 35),
  };

  const eHipL = readEuler(built.joints.hipL.quaternion, 'XZY');
  const eHipR = readEuler(built.joints.hipR.quaternion, 'XZY');
  pose.hipL = {
    x: clamp(Math.round(-eHipL.x * R2D), -35, 135),
    y: clamp(Math.round(eHipL.y * R2D), -45, 50),
    z: clamp(Math.round(eHipL.z * R2D), -25, 65),
  };
  pose.hipR = {
    x: clamp(Math.round(-eHipR.x * R2D), -35, 135),
    y: clamp(Math.round(-eHipR.y * R2D), -45, 50),
    z: clamp(Math.round(-eHipR.z * R2D), -25, 65),
  };

  const eKneeL = readEuler(built.joints.kneeL.quaternion, 'XYZ');
  const eKneeR = readEuler(built.joints.kneeR.quaternion, 'XYZ');
  pose.kneeL.x = clamp(Math.round(eKneeL.x * R2D), 0, 145);
  pose.kneeR.x = clamp(Math.round(eKneeR.x * R2D), 0, 145);

  const eAnkL = readEuler(built.joints.ankleL.quaternion, 'XZY');
  const eAnkR = readEuler(built.joints.ankleR.quaternion, 'XZY');
  pose.ankleL = {
    x: clamp(Math.round(-eAnkL.x * R2D), -45, 45),
    y: 0,
    z: clamp(Math.round(-eAnkL.z * R2D), -25, 25),
  };
  pose.ankleR = {
    x: clamp(Math.round(-eAnkR.x * R2D), -45, 45),
    y: 0,
    z: clamp(Math.round(eAnkR.z * R2D), -25, 25),
  };

  const eShL = readEuler(built.joints.shoulderL.quaternion, 'XZY');
  const eShR = readEuler(built.joints.shoulderR.quaternion, 'XZY');
  pose.shoulderL = {
    x: clamp(Math.round(-eShL.x * R2D), -55, 175),
    y: clamp(Math.round(eShL.y * R2D), -90, 90),
    z: clamp(Math.round(eShL.z * R2D), -30, 170),
  };
  pose.shoulderR = {
    x: clamp(Math.round(-eShR.x * R2D), -55, 175),
    y: clamp(Math.round(-eShR.y * R2D), -90, 90),
    z: clamp(Math.round(-eShR.z * R2D), -30, 170),
  };

  const eElbL = readEuler(built.joints.elbowL.quaternion, 'XYZ');
  const eElbR = readEuler(built.joints.elbowR.quaternion, 'XYZ');
  pose.elbowL = {
    x: clamp(Math.round(-eElbL.x * R2D), 0, 148),
    y: clamp(Math.round(eElbL.y * R2D), -85, 85),
    z: 0,
  };
  pose.elbowR = {
    x: clamp(Math.round(-eElbR.x * R2D), 0, 148),
    y: clamp(Math.round(-eElbR.y * R2D), -85, 85),
    z: 0,
  };

  const eWrL = readEuler(built.joints.wristL.quaternion, 'XYZ');
  const eWrR = readEuler(built.joints.wristR.quaternion, 'XYZ');
  pose.wristL = {
    x: clamp(Math.round(-eWrL.x * R2D), -75, 75),
    y: 0,
    z: clamp(Math.round(-eWrL.z * R2D), -30, 30),
  };
  pose.wristR = {
    x: clamp(Math.round(-eWrR.x * R2D), -75, 75),
    y: 0,
    z: clamp(Math.round(eWrR.z * R2D), -30, 30),
  };

  return pose;
}

export function buildDiagnostics(m: PostureModifiers): BiomechanicsDiagnostic[] {
  const out: BiomechanicsDiagnostic[] = [];
  if (m.spineCurveDeg >= 14) {
    out.push({ label: '腰椎圆背 / 屈曲代偿', level: 'danger' });
  } else if (m.spineCurveDeg <= -13) {
    out.push({ label: '腰椎过度反弓 / 塌腰', level: 'danger' });
  }
  if (m.kneeValgusDeg <= -11) {
    out.push({ label: '膝关节动态内扣 (Valgus)', level: 'danger' });
  } else if (m.kneeValgusDeg >= 16) {
    out.push({ label: '膝盖过度外撇', level: 'warn' });
  }
  if (m.elbowFlareDeg >= 22) {
    out.push({ label: '手肘过度外翻 (肩峰压力)', level: 'warn' });
  }
  if (m.heelLiftDeg >= 9) {
    out.push({ label: '足跟离地 / 踝背屈受限', level: 'warn' });
  }
  if (m.trunkLeanOffsetDeg >= 14) {
    out.push({ label: '躯干过度前倾', level: 'warn' });
  } else if (m.trunkLeanOffsetDeg <= -12) {
    out.push({ label: '躯干后仰 / 提臀借力', level: 'warn' });
  }
  if (Math.abs(m.asymmetryDeg) >= 7) {
    out.push({ label: '左右偏斜 / 受力不均', level: 'warn' });
  }
  if (m.neckPitchOffsetDeg <= -15) {
    out.push({ label: '仰头折颈代偿', level: 'warn' });
  } else if (m.neckPitchOffsetDeg >= 15) {
    out.push({ label: '低头探颈含胸', level: 'warn' });
  }
  if (out.length === 0) {
    out.push({ label: '锁地闭链 + 动捕标准力线', level: 'good' });
  }
  return out;
}

export interface DeskBreakCatalogItem {
  id: string;
  en: string;
  category: string;
  duration: number;
  steps_en?: string[];
}

export class MotionLibraryManager {
  private readonly sources: Map<MotionSourceType, SourceRigInstance> = new Map();
  private readonly uploadedClips: Map<string, { rig: SourceRigInstance; clip: THREE.AnimationClip }> = new Map();
  public deskBreakCatalog: DeskBreakCatalogItem[] = [];
  public mesh2MotionClipNames: string[] = [];

  public async loadBuiltInLibraries(): Promise<void> {
    const loader = new GLTFLoader();

    const loadGlb = async (url: string): Promise<{ scene: THREE.Object3D; animations: THREE.AnimationClip[] }> => {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`加载动画库失败 (${url}): HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const gltf = await loader.parseAsync(buf, '');
      return { scene: gltf.scene, animations: gltf.animations || [] };
    };

    const [dbGlb, m2mGlb, dbJson] = await Promise.all([
      loadGlb('/models/desk-break-exercises.glb'),
      loadGlb('/models/mesh2motion-addon.glb'),
      fetch('/models/desk-break-exercises.json').then((r) => (r.ok ? r.json() : { exercises: [] })),
    ]);

    this.sources.set('desk-break', new SourceRigInstance(dbGlb.scene, dbGlb.animations));
    this.sources.set('mesh2motion', new SourceRigInstance(m2mGlb.scene, m2mGlb.animations));
    this.mesh2MotionClipNames = m2mGlb.animations.map((a) => a.name);

    const list = Array.isArray(dbJson?.exercises) ? dbJson.exercises : [];
    this.deskBreakCatalog = list.map((item: DeskBreakCatalogItem) => ({
      id: item.id,
      en: item.en || item.id,
      category: item.category || 'general',
      duration: typeof item.duration === 'number' ? item.duration : 2.5,
      steps_en: item.steps_en,
    }));
  }

  public async loadLocalMotionFile(
    file: File
  ): Promise<{ clipName: string; duration: number }[]> {
    const name = file.name.toLowerCase();
    const out: { clipName: string; duration: number }[] = [];

    if (name.endsWith('.bvh')) {
      const text = await file.text();
      const bvh = new BVHLoader().parse(text);
      const container = new THREE.Group();
      const rootBone = bvh.skeleton.bones[0];
      if (!rootBone) throw new Error('BVH 文件中未找到骨骼节点');
      container.add(rootBone);
      const clipName = `${file.name.replace(/\.bvh$/i, '')}`;
      bvh.clip.name = clipName;
      const rig = new SourceRigInstance(container, [bvh.clip]);
      const uniqueKey = `upload-${Date.now()}-${clipName}`;
      this.uploadedClips.set(uniqueKey, { rig, clip: bvh.clip });
      out.push({ clipName: uniqueKey, duration: bvh.clip.duration || 2.0 });
    } else if (name.endsWith('.glb') || name.endsWith('.gltf')) {
      const buf = await file.arrayBuffer();
      const gltf = await new GLTFLoader().parseAsync(buf, '');
      const anims = gltf.animations || [];
      if (anims.length === 0) throw new Error('GLB/GLTF 文件中未包含骨骼动画轨迹');
      const rig = new SourceRigInstance(gltf.scene, anims);
      for (const clip of anims) {
        const uniqueKey = `upload-${Date.now()}-${clip.name}`;
        this.uploadedClips.set(uniqueKey, { rig, clip });
        out.push({ clipName: uniqueKey, duration: clip.duration || 2.0 });
      }
    } else {
      throw new Error('仅支持 .bvh、.glb 或 .gltf 骨骼动画文件');
    }

    return out;
  }

  public evaluate(
    built: BuiltSkeleton,
    source: MotionSourceType,
    clipName: string,
    phase: number,
    amplitude: number,
    groundContact: GroundContactMode,
    barbellActive: boolean,
    modifiers: PostureModifiers = createDefaultModifiers(),
    jointOffsets: Pose = createZeroPose()
  ): { pose: Pose; telemetry: BiomechanicsTelemetry } | null {
    if (source === 'uploaded') {
      const item = this.uploadedClips.get(clipName);
      if (!item) return null;
      return item.rig.evaluateToSkeleton(
        built,
        item.clip.name,
        phase,
        amplitude,
        groundContact,
        barbellActive,
        modifiers,
        jointOffsets
      );
    }

    const rig = this.sources.get(source);
    if (!rig) return null;
    return rig.evaluateToSkeleton(
      built,
      clipName,
      phase,
      amplitude,
      groundContact,
      barbellActive,
      modifiers,
      jointOffsets
    );
  }
}
