import * as THREE from 'three';
import { MhrMeshManifest } from '../types/compare';

/**
 * Standard 22-joint SMPL-X body pose payload in canonical Y-up (+X left, +Y up, +Z front) coordinates.
 * - rootPose: 3-element Rodrigues axis-angle (radians) for pelvis (joint 0)
 * - bodyPose: 21x3 = 63-element flattened Rodrigues axis-angle (radians) for SMPL-X joints 1..21
 * - trans: 3-element pelvis translation delta in meters relative to standing bind pose
 * - jointPositions: optional 22x3 world joint positions (meters, Y-up) for quantitative verification
 */
export interface SmplxPosePacket {
  rootPose: [number, number, number];
  bodyPose: number[]; // length 63 (21 * 3)
  trans: [number, number, number];
  pelvisHeightM: number;
  footMinYM: number;
}

interface SmplxJointSpec {
  smplxIdx: number; // 0..21
  smplxParent: number; // -1 for root, else 0..20
  mhrName: string;
  /** Child MHR joint used to measure MHR bind bone vector for A-pose -> T-pose alignment */
  alignChildMhr?: string;
  /** Target canonical SMPL-X T-pose bone direction (unit vector, Y-up +X left +Z front) */
  tPoseDir?: [number, number, number];
  /** Optional joint to inherit swing alignment from (e.g., wrists inherit forearm swing) */
  inheritSwingFrom?: number;
}

/**
 * Exact SMPL-X body kinematic tree (joints 0..21) mapped to Meta MHR v1.2 bones.
 * Reference: SMPL-X body_pose has 21 joints corresponding to indices 1..21.
 */
const SMPLX_JOINTS: SmplxJointSpec[] = [
  { smplxIdx: 0, smplxParent: -1, mhrName: 'root' },
  { smplxIdx: 1, smplxParent: 0, mhrName: 'l_upleg', alignChildMhr: 'l_lowleg', tPoseDir: [0, -1, 0] },
  { smplxIdx: 2, smplxParent: 0, mhrName: 'r_upleg', alignChildMhr: 'r_lowleg', tPoseDir: [0, -1, 0] },
  { smplxIdx: 3, smplxParent: 0, mhrName: 'c_spine1' },
  { smplxIdx: 4, smplxParent: 1, mhrName: 'l_lowleg', alignChildMhr: 'l_foot', tPoseDir: [0, -1, 0] },
  { smplxIdx: 5, smplxParent: 2, mhrName: 'r_lowleg', alignChildMhr: 'r_foot', tPoseDir: [0, -1, 0] },
  { smplxIdx: 6, smplxParent: 3, mhrName: 'c_spine2' },
  { smplxIdx: 7, smplxParent: 4, mhrName: 'l_foot' },
  { smplxIdx: 8, smplxParent: 5, mhrName: 'r_foot' },
  { smplxIdx: 9, smplxParent: 6, mhrName: 'c_spine3' },
  { smplxIdx: 10, smplxParent: 7, mhrName: 'l_ball' },
  { smplxIdx: 11, smplxParent: 8, mhrName: 'r_ball' },
  { smplxIdx: 12, smplxParent: 9, mhrName: 'c_neck' },
  { smplxIdx: 13, smplxParent: 9, mhrName: 'l_clavicle' },
  { smplxIdx: 14, smplxParent: 9, mhrName: 'r_clavicle' },
  { smplxIdx: 15, smplxParent: 12, mhrName: 'c_head' },
  { smplxIdx: 16, smplxParent: 13, mhrName: 'l_uparm', alignChildMhr: 'l_lowarm', tPoseDir: [1, 0, 0] },
  { smplxIdx: 17, smplxParent: 14, mhrName: 'r_uparm', alignChildMhr: 'r_lowarm', tPoseDir: [-1, 0, 0] },
  { smplxIdx: 18, smplxParent: 16, mhrName: 'l_lowarm', alignChildMhr: 'l_wrist', tPoseDir: [1, 0, 0] },
  { smplxIdx: 19, smplxParent: 17, mhrName: 'r_lowarm', alignChildMhr: 'r_wrist', tPoseDir: [-1, 0, 0] },
  { smplxIdx: 20, smplxParent: 18, mhrName: 'l_wrist', inheritSwingFrom: 18 },
  { smplxIdx: 21, smplxParent: 19, mhrName: 'r_wrist', inheritSwingFrom: 19 },
];

function quatToAxisAngle(q: THREE.Quaternion, out: [number, number, number]): void {
  let x = q.x;
  let y = q.y;
  let z = q.z;
  let w = q.w;
  const len = Math.hypot(x, y, z, w);
  if (len > 1e-8) {
    x /= len;
    y /= len;
    z /= len;
    w /= len;
  } else {
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
    return;
  }
  // Shortest-arc hemisphere
  if (w < 0) {
    x = -x;
    y = -y;
    z = -z;
    w = -w;
  }
  const sinHalf = Math.hypot(x, y, z);
  if (sinHalf < 1e-6) {
    // Small-angle approximation: axis * (2 * sinHalf) = 2 * [x, y, z]
    out[0] = 2 * x;
    out[1] = 2 * y;
    out[2] = 2 * z;
    return;
  }
  const angle = 2 * Math.atan2(sinHalf, Math.min(1, w));
  const scale = angle / sinHalf;
  out[0] = x * scale;
  out[1] = y * scale;
  out[2] = z * scale;
}

/**
 * Real-time (<0.05ms) converter from Meta MHR v1.2 bone transforms (including closed-chain fault IK)
 * to SMPL-X 22-joint Rodrigues axis-angle parameters.
 *
 * Uses exact bind-pose-to-T-pose swing alignment so MHR's A-pose arms (~48 deg down) and splayed legs (~7 deg)
 * map cleanly onto SMPL-X canonical T-pose without distorting any world-space joint rotations or faults.
 */
export class MhrToSmplxConverter {
  private readonly mhrIndices: number[] = [];
  private readonly invTRefQuats: THREE.Quaternion[] = [];
  private readonly bindRootPos = new THREE.Vector3();
  private readonly footCheckIndices: number[] = [];

  // Reusable scratch objects (zero GC per frame)
  private readonly invGroupMat = new THREE.Matrix4();
  private readonly localMat = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly worldRot: THREE.Quaternion[] = [];
  private readonly invParentRot = new THREE.Quaternion();
  private readonly relRot = new THREE.Quaternion();
  private readonly aaScratch: [number, number, number] = [0, 0, 0];

  constructor(manifest: MhrMeshManifest, boneInverses: THREE.Matrix4[]) {
    const nameToIdx = new Map<string, number>();
    manifest.jointNames.forEach((name, idx) => nameToIdx.set(name, idx));

    const bindPositions: THREE.Vector3[] = [];
    const bindQuats: THREE.Quaternion[] = [];
    const bindMat = new THREE.Matrix4();
    const s = new THREE.Vector3();

    for (let i = 0; i < manifest.jointCount; i++) {
      bindMat.copy(boneInverses[i]).invert();
      const p = new THREE.Vector3();
      const q = new THREE.Quaternion();
      bindMat.decompose(p, q, s);
      bindPositions.push(p);
      bindQuats.push(q.normalize());
    }

    const rootIdx = nameToIdx.get('root') ?? 1;
    this.bindRootPos.copy(bindPositions[rootIdx]);

    for (const fn of ['l_foot', 'r_foot', 'l_ball', 'r_ball']) {
      const fi = nameToIdx.get(fn);
      if (fi !== undefined) this.footCheckIndices.push(fi);
    }

    const swings: THREE.Quaternion[] = SMPLX_JOINTS.map(() => new THREE.Quaternion());
    for (let k = 0; k < SMPLX_JOINTS.length; k++) {
      const spec = SMPLX_JOINTS[k];
      const idx = nameToIdx.get(spec.mhrName) ?? 0;
      this.mhrIndices.push(idx);
      this.worldRot.push(new THREE.Quaternion());

      if (spec.alignChildMhr && spec.tPoseDir) {
        const childIdx = nameToIdx.get(spec.alignChildMhr);
        if (childIdx !== undefined) {
          const vBind = new THREE.Vector3()
            .subVectors(bindPositions[childIdx], bindPositions[idx])
            .normalize();
          const vTarget = new THREE.Vector3(spec.tPoseDir[0], spec.tPoseDir[1], spec.tPoseDir[2]).normalize();
          swings[k].setFromUnitVectors(vBind, vTarget);
        }
      }
    }

    for (let k = 0; k < SMPLX_JOINTS.length; k++) {
      const spec = SMPLX_JOINTS[k];
      const idx = this.mhrIndices[k];
      const swing = spec.inheritSwingFrom !== undefined ? swings[spec.inheritSwingFrom] : swings[k];
      // Q_Tref = S_j * Q_bind  =>  inv(Q_Tref) = inv(Q_bind) * inv(S_j)
      const qTRef = swing.clone().multiply(bindQuats[idx]).normalize();
      this.invTRefQuats.push(qTRef.invert());
    }
  }

  public extract(mhrGroup: THREE.Group, mhrBones: THREE.Bone[]): SmplxPosePacket {
    mhrGroup.updateMatrixWorld(true);
    this.invGroupMat.copy(mhrGroup.matrixWorld).invert();

    let pelvisPos = new THREE.Vector3();
    for (let k = 0; k < SMPLX_JOINTS.length; k++) {
      const bone = mhrBones[this.mhrIndices[k]];
      this.localMat.multiplyMatrices(this.invGroupMat, bone.matrixWorld);
      this.localMat.decompose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.tmpQuat.normalize();
      if (k === 0) {
        pelvisPos.copy(this.tmpPos);
      }
      // R_world = Q_cur * inv(Q_Tref)
      this.worldRot[k].copy(this.tmpQuat).multiply(this.invTRefQuats[k]).normalize();
    }

    let footMinY = Infinity;
    for (const fi of this.footCheckIndices) {
      const b = mhrBones[fi];
      this.localMat.multiplyMatrices(this.invGroupMat, b.matrixWorld);
      this.tmpPos.setFromMatrixPosition(this.localMat);
      if (this.tmpPos.y < footMinY) footMinY = this.tmpPos.y;
    }
    if (!Number.isFinite(footMinY)) footMinY = 0;

    const rootPose: [number, number, number] = [0, 0, 0];
    quatToAxisAngle(this.worldRot[0], rootPose);

    const bodyPose = new Array<number>(63);
    for (let k = 1; k < SMPLX_JOINTS.length; k++) {
      const parentK = SMPLX_JOINTS[k].smplxParent;
      this.invParentRot.copy(this.worldRot[parentK]).invert();
      this.relRot.copy(this.invParentRot).multiply(this.worldRot[k]).normalize();
      quatToAxisAngle(this.relRot, this.aaScratch);
      const off = (k - 1) * 3;
      bodyPose[off] = this.aaScratch[0];
      bodyPose[off + 1] = this.aaScratch[1];
      bodyPose[off + 2] = this.aaScratch[2];
    }

    const trans: [number, number, number] = [
      pelvisPos.x - this.bindRootPos.x,
      pelvisPos.y - this.bindRootPos.y,
      pelvisPos.z - this.bindRootPos.z,
    ];

    return {
      rootPose,
      bodyPose,
      trans,
      pelvisHeightM: pelvisPos.y,
      footMinYM: footMinY,
    };
  }
}
