import * as THREE from 'three';
import {
  BiomechanicsTelemetry,
  EquipmentType,
  GroundContactMode,
  GroundMode,
  JointId,
  MotionSourceType,
  Pose,
  PostureModifiers,
} from '../types/skeleton';
import { BoneMaterialSet } from './BoneMaterials';
import { BuiltSkeleton } from './MedicalSkeletonLoader';
import { MotionLibraryManager } from './MotionRetargeter';

const D2R = Math.PI / 180;

export class SkeletonRig {
  public readonly built: BuiltSkeleton;
  private readonly mats: BoneMaterialSet;
  private readonly motionLib: MotionLibraryManager;
  private selectedJoint: JointId | null = null;
  private hoveredJoint: JointId | null = null;
  private activeEquipment: EquipmentType = 'none';

  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpVecC = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly xAxis = new THREE.Vector3(1, 0, 0);

  constructor(built: BuiltSkeleton, mats: BoneMaterialSet, motionLib: MotionLibraryManager) {
    this.built = built;
    this.mats = mats;
    this.motionLib = motionLib;
  }

  public applyRetargetedClip(
    source: MotionSourceType,
    clipName: string,
    phase: number,
    amplitude: number,
    groundContact: GroundContactMode,
    modifiers?: PostureModifiers,
    jointOffsets?: Pose
  ): { pose: Pose; telemetry: BiomechanicsTelemetry } | null {
    return this.motionLib.evaluate(
      this.built,
      source,
      clipName,
      phase,
      amplitude,
      groundContact,
      this.activeEquipment === 'barbell',
      modifiers,
      jointOffsets
    );
  }

  public applyPose(pose: Pose, groundMode: GroundMode): BiomechanicsTelemetry {
    const j = this.built.joints;

    this.built.root.position.set(0, 0, 0);
    this.built.root.rotation.set(0, 0, 0);
    j.hips.position.copy(this.built.rest.pivots.hips);

    j.hips.rotation.set(pose.hips.x * D2R, pose.hips.y * D2R, -pose.hips.z * D2R, 'YXZ');
    j.spineLower.rotation.set(pose.spineLower.x * D2R, pose.spineLower.y * D2R, -pose.spineLower.z * D2R, 'YXZ');
    j.spineUpper.rotation.set(pose.spineUpper.x * D2R, pose.spineUpper.y * D2R, -pose.spineUpper.z * D2R, 'YXZ');
    j.neck.rotation.set(pose.neck.x * D2R, pose.neck.y * D2R, -pose.neck.z * D2R, 'YXZ');

    j.shoulderL.rotation.set(-pose.shoulderL.x * D2R, pose.shoulderL.y * D2R, pose.shoulderL.z * D2R, 'XZY');
    j.shoulderR.rotation.set(-pose.shoulderR.x * D2R, -pose.shoulderR.y * D2R, -pose.shoulderR.z * D2R, 'XZY');

    j.elbowL.rotation.set(-pose.elbowL.x * D2R, pose.elbowL.y * D2R, 0, 'XYZ');
    j.elbowR.rotation.set(-pose.elbowR.x * D2R, -pose.elbowR.y * D2R, 0, 'XYZ');

    j.wristL.rotation.set(-pose.wristL.x * D2R, 0, -pose.wristL.z * D2R, 'XYZ');
    j.wristR.rotation.set(-pose.wristR.x * D2R, 0, pose.wristR.z * D2R, 'XYZ');

    j.hipL.rotation.set(-pose.hipL.x * D2R, pose.hipL.y * D2R, pose.hipL.z * D2R, 'XZY');
    j.hipR.rotation.set(-pose.hipR.x * D2R, -pose.hipR.y * D2R, -pose.hipR.z * D2R, 'XZY');

    j.kneeL.rotation.set(pose.kneeL.x * D2R, 0, 0, 'XYZ');
    j.kneeR.rotation.set(pose.kneeR.x * D2R, 0, 0, 'XYZ');
    this.built.patellaL.rotation.set(pose.kneeL.x * 0.45 * D2R, 0, 0);
    this.built.patellaR.rotation.set(pose.kneeR.x * 0.45 * D2R, 0, 0);

    j.ankleL.rotation.set(-pose.ankleL.x * D2R, 0, -pose.ankleL.z * D2R, 'XZY');
    j.ankleR.rotation.set(-pose.ankleR.x * D2R, 0, pose.ankleR.z * D2R, 'XZY');

    this.built.root.updateMatrixWorld(true);

    const m = this.built.markers;
    let minY = Infinity;

    if (groundMode === 'feet') {
      for (const obj of [m.heelL, m.toeL, m.heelR, m.toeR]) {
        obj.getWorldPosition(this.tmpVecA);
        if (this.tmpVecA.y < minY) minY = this.tmpVecA.y;
      }
      if (Number.isFinite(minY)) {
        this.built.root.position.y -= minY;
      }
    } else if (groundMode === 'plank') {
      for (const obj of [m.toeL, m.toeR, m.palmL, m.palmR]) {
        obj.getWorldPosition(this.tmpVecA);
        if (this.tmpVecA.y < minY) minY = this.tmpVecA.y;
      }
      if (Number.isFinite(minY)) {
        this.built.root.position.y -= minY;
      }
    } else {
      for (const obj of [m.heelL, m.toeL, m.heelR, m.toeR, m.palmL, m.palmR]) {
        obj.getWorldPosition(this.tmpVecA);
        if (this.tmpVecA.y < minY) minY = this.tmpVecA.y;
      }
      if (Number.isFinite(minY) && minY < 0) {
        this.built.root.position.y -= minY;
      }
    }

    this.built.root.updateMatrixWorld(true);

    if (this.activeEquipment === 'barbell') {
      m.palmL.getWorldPosition(this.tmpVecA);
      m.palmR.getWorldPosition(this.tmpVecB);
      this.built.barbell.position.lerpVectors(this.tmpVecA, this.tmpVecB, 0.5);
      this.tmpVecC.subVectors(this.tmpVecA, this.tmpVecB);
      if (this.tmpVecC.lengthSq() > 1e-5) {
        this.tmpVecC.normalize();
        this.tmpQuat.setFromUnitVectors(this.xAxis, this.tmpVecC);
        this.built.barbell.quaternion.copy(this.tmpQuat);
      }
      this.built.barbell.updateMatrixWorld(true);
    }

    return {
      mode: 'fk',
      trunkLeanDeg: Math.round(pose.hips.x + pose.spineLower.x + pose.spineUpper.x),
      hipFlexDeg: Math.round(pose.hipL.x),
      kneeFlexDeg: Math.round(pose.kneeL.x),
      ankleDorsiDeg: Math.round(pose.ankleL.x),
      elbowFlexDeg: Math.round(pose.elbowL.x),
      footLocked: groundMode === 'feet',
      diagnostics: [{ label: '手动摆姿模式 (FK)', level: 'good' }],
    };
  }

  public getCenterOfMass(out = new THREE.Vector3()): THREE.Vector3 {
    const j = this.built.joints;
    const m = this.built.markers;

    const addWeighted = (obj: THREE.Object3D, weight: number, acc: THREE.Vector3) => {
      obj.getWorldPosition(this.tmpVecA);
      acc.addScaledVector(this.tmpVecA, weight);
    };

    out.set(0, 0, 0);
    addWeighted(j.hips, 0.30, out);
    addWeighted(j.spineUpper, 0.28, out);
    addWeighted(m.headTop, 0.08, out);
    addWeighted(m.thighMidL, 0.07, out);
    addWeighted(m.thighMidR, 0.07, out);
    addWeighted(m.shinMidL, 0.05, out);
    addWeighted(m.shinMidR, 0.05, out);
    addWeighted(m.upperArmMidL, 0.05, out);
    addWeighted(m.upperArmMidR, 0.05, out);
    return out;
  }

  public getJointWorldPosition(id: JointId, out = new THREE.Vector3()): THREE.Vector3 {
    this.built.joints[id].getWorldPosition(out);
    return out;
  }

  public setSelectedJoint(id: JointId | null): void {
    if (this.selectedJoint === id) return;
    this.selectedJoint = id;
    this.refreshJointMaterials();
  }

  public setHoveredJoint(id: JointId | null): void {
    if (this.hoveredJoint === id) return;
    this.hoveredJoint = id;
    this.refreshJointMaterials();
  }

  private refreshJointMaterials(): void {
    for (const [id, meshes] of Object.entries(this.built.jointMeshes) as [JointId, THREE.Mesh[]][]) {
      const isSelected = id === this.selectedJoint;
      const isHovered = id === this.hoveredJoint;

      for (const mesh of meshes) {
        const base = mesh.userData.baseMaterial as THREE.Material;
        if (base === this.mats.cavity) {
          mesh.material = base;
          continue;
        }
        if (isSelected) {
          mesh.material = this.mats.selectedBone;
        } else if (isHovered) {
          mesh.material = this.mats.hoveredBone;
        } else {
          mesh.material = base;
        }
      }
    }
  }

  public setMuscleHighlight(activeMuscles: string[], visible: boolean): void {
    const activeSet = new Set(activeMuscles);
    for (const [name, groups] of Object.entries(this.built.muscleGroups)) {
      const isActive = activeSet.has(name);
      for (const grp of groups) {
        grp.visible = visible;
        const mesh = grp.children[0] as THREE.Mesh | undefined;
        if (mesh) {
          mesh.material = isActive ? this.mats.muscleActive : this.mats.muscleIdle;
        }
      }
    }
  }

  public setEquipment(eq: EquipmentType): void {
    this.activeEquipment = eq;
    this.built.dumbbellL.visible = eq === 'dumbbells';
    this.built.dumbbellR.visible = eq === 'dumbbells';
    this.built.barbell.visible = eq === 'barbell';
  }
}
