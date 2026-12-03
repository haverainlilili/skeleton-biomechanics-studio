import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { JointId } from '../types/skeleton';
import { BoneMaterialSet } from './BoneMaterials';

export interface SkeletonMarkers {
  heelL: THREE.Object3D;
  toeL: THREE.Object3D;
  heelR: THREE.Object3D;
  toeR: THREE.Object3D;
  palmL: THREE.Object3D;
  palmR: THREE.Object3D;
  headTop: THREE.Object3D;
  thighMidL: THREE.Object3D;
  thighMidR: THREE.Object3D;
  shinMidL: THREE.Object3D;
  shinMidR: THREE.Object3D;
  upperArmMidL: THREE.Object3D;
  upperArmMidR: THREE.Object3D;
  barRackLocal: THREE.Object3D;
}

export interface SkeletonRestMetrics {
  pivots: Record<JointId, THREE.Vector3>;
  thighLenL: number;
  thighLenR: number;
  shinLenL: number;
  shinLenR: number;
  upperArmLenL: number;
  upperArmLenR: number;
  forearmLenL: number;
  forearmLenR: number;
  ankleHeight: number;
  palmDistFromWristL: number;
  palmDistFromWristR: number;
  restDirs: {
    thighL: THREE.Vector3;
    thighR: THREE.Vector3;
    shinL: THREE.Vector3;
    shinR: THREE.Vector3;
    upperArmL: THREE.Vector3;
    upperArmR: THREE.Vector3;
    forearmL: THREE.Vector3;
    forearmR: THREE.Vector3;
  };
}

export interface BuiltSkeleton {
  root: THREE.Group;
  joints: Record<JointId, THREE.Group>;
  patellaL: THREE.Group;
  patellaR: THREE.Group;
  jointMeshes: Record<JointId, THREE.Mesh[]>;
  markers: SkeletonMarkers;
  rest: SkeletonRestMetrics;
  muscleGroups: Record<string, THREE.Group[]>;
  dumbbellL: THREE.Group;
  dumbbellR: THREE.Group;
  barbell: THREE.Group;
}

function mapBoneNameToJoint(name: string): JointId | 'patellaL' | 'patellaR' {
  const n = name.toLowerCase();

  // Patellae tracked separately for realistic knee-cap glide
  if (n === 'left-patella') return 'patellaL';
  if (n === 'right-patella') return 'patellaR';

  // Pelvis & sacrum
  if (
    n === 'sacrum' ||
    n === 'left-hip-bone' ||
    n === 'right-hip-bone' ||
    n === 'intervertebral-disc-l5-s1'
  ) {
    return 'hips';
  }

  // Lumbar spine
  if (n.includes('lumbar-vertebra') || /intervertebral-disc-(t12-l1|l[1-4]-l[2-5])/.test(n)) {
    return 'spineLower';
  }

  // Cervical spine & skull
  if (
    n.includes('cervical-vertebra') ||
    n === 'atlas-c1' ||
    n === 'axis-c2' ||
    /intervertebral-disc-c/.test(n) ||
    /frontal|parietal|occipital|temporal|sphenoid|ethmoid|nasal|lacrimal|zygomatic|maxilla|palatine|vomer|mandible|hyoid/.test(
      n
    )
  ) {
    return 'neck';
  }

  // Thoracic spine, ribs, sternum, clavicle, scapula
  if (
    n.includes('thoracic-vertebra') ||
    /intervertebral-disc-t/.test(n) ||
    n.includes('rib') ||
    n.includes('costal-cartilage') ||
    n.includes('sternum') ||
    n === 'xiphoid-process' ||
    n.includes('clavicle') ||
    n.includes('scapula')
  ) {
    return 'spineUpper';
  }

  // Left Upper Limb
  if (n.startsWith('left-')) {
    if (n === 'left-humerus') return 'shoulderL';
    if (n === 'left-radius' || n === 'left-ulna') return 'elbowL';
    if (
      /scaphoid|lunate|triquetral|pisiform|trapezium|trapezoid|capitate|hamate|metacarpal|thumb|finger/.test(
        n
      )
    ) {
      return 'wristL';
    }
    if (n === 'left-femur') return 'hipL';
    if (n === 'left-tibia' || n === 'left-fibula') return 'kneeL';
    if (
      /talus|calcaneus|navicular|cuboid|cuneiform|metatarsal|toe|foot/.test(n)
    ) {
      return 'ankleL';
    }
  }

  // Right Upper & Lower Limb
  if (n.startsWith('right-')) {
    if (n === 'right-humerus') return 'shoulderR';
    if (n === 'right-radius' || n === 'right-ulna') return 'elbowR';
    if (
      /scaphoid|lunate|triquetral|pisiform|trapezium|trapezoid|capitate|hamate|metacarpal|thumb|finger/.test(
        n
      )
    ) {
      return 'wristR';
    }
    if (n === 'right-femur') return 'hipR';
    if (n === 'right-tibia' || n === 'right-fibula') return 'kneeR';
    if (
      /talus|calcaneus|navicular|cuboid|cuneiform|metatarsal|toe|foot/.test(n)
    ) {
      return 'ankleR';
    }
  }

  return 'spineUpper';
}

function getBox(geo: THREE.BufferGeometry): THREE.Box3 {
  if (!geo.boundingBox) geo.computeBoundingBox();
  return geo.boundingBox!;
}

function getCenter(mesh: THREE.Mesh): THREE.Vector3 {
  return getBox(mesh.geometry).getCenter(new THREE.Vector3());
}

/**
 * Compute centroid of vertices within a vertical fraction [yFracMin, yFracMax] of the mesh's Y bounding box.
 * Optional xFilter lets us pick the medial femoral/humeral head inside the socket!
 */
function getBandCentroid(
  mesh: THREE.Mesh,
  yFracMin: number,
  yFracMax: number,
  xFilter?: (vx: number, box: THREE.Box3) => boolean
): THREE.Vector3 {
  const geo = mesh.geometry;
  const box = getBox(geo);
  const h = box.max.y - box.min.y;
  const yLow = box.min.y + h * yFracMin;
  const yHigh = box.min.y + h * yFracMax;
  const pos = geo.getAttribute('position');

  const sum = new THREE.Vector3();
  let count = 0;

  for (let i = 0; i < pos.count; i++) {
    const vy = pos.getY(i);
    if (vy >= yLow && vy <= yHigh) {
      const vx = pos.getX(i);
      if (xFilter && !xFilter(vx, box)) continue;
      sum.x += vx;
      sum.y += vy;
      sum.z += pos.getZ(i);
      count++;
    }
  }

  if (count === 0) return getCenter(mesh);
  return sum.divideScalar(count);
}

/** Build dumbbell prop centered at origin along local X */
function buildDumbbell(mats: BoneMaterialSet): THREE.Group {
  const g = new THREE.Group();
  const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.24, 12), mats.metal);
  bar.rotation.z = Math.PI / 2;
  bar.castShadow = true;
  g.add(bar);

  const plateGeo = new THREE.CylinderGeometry(0.058, 0.058, 0.030, 6);
  for (const s of [-1, 1]) {
    const plateOuter = new THREE.Mesh(plateGeo, mats.rubber);
    plateOuter.rotation.z = Math.PI / 2;
    plateOuter.position.x = s * 0.092;
    plateOuter.castShadow = true;
    g.add(plateOuter);

    const plateInner = new THREE.Mesh(new THREE.CylinderGeometry(0.047, 0.047, 0.020, 6), mats.rubber);
    plateInner.rotation.z = Math.PI / 2;
    plateInner.position.x = s * 0.064;
    plateInner.castShadow = true;
    g.add(plateInner);
  }
  return g;
}

/** Build Olympic 20kg barbell prop centered at origin along local X (450mm standard 20kg bumper diameter -> r=0.225m) */
function buildBarbell(mats: BoneMaterialSet): THREE.Group {
  const g = new THREE.Group();
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 2.04, 16), mats.metal);
  shaft.rotation.z = Math.PI / 2;
  shaft.castShadow = true;
  g.add(shaft);

  const sleeveGeo = new THREE.CylinderGeometry(0.024, 0.024, 0.34, 14);
  const bumperGeo = new THREE.CylinderGeometry(0.22, 0.22, 0.044, 28);
  const innerPlateGeo = new THREE.CylinderGeometry(0.175, 0.175, 0.032, 28);

  for (const s of [-1, 1]) {
    const sleeve = new THREE.Mesh(sleeveGeo, mats.metal);
    sleeve.rotation.z = Math.PI / 2;
    sleeve.position.x = s * 0.84;
    sleeve.castShadow = true;
    g.add(sleeve);

    const bumper = new THREE.Mesh(bumperGeo, mats.rubber);
    bumper.rotation.z = Math.PI / 2;
    bumper.position.x = s * 0.72;
    bumper.castShadow = true;
    g.add(bumper);

    const innerPlate = new THREE.Mesh(innerPlateGeo, mats.rubber);
    innerPlate.rotation.z = Math.PI / 2;
    innerPlate.position.x = s * 0.77;
    innerPlate.castShadow = true;
    g.add(innerPlate);
  }
  return g;
}

export async function loadMedicalSkeleton(
  mats: BoneMaterialSet,
  onProgress?: (pct: number) => void
): Promise<BuiltSkeleton> {
  if (onProgress) onProgress(10);

  const response = await fetch('/models/skeleton.glb');
  if (!response.ok) {
    throw new Error(`无法加载医学骨骼模型 (/models/skeleton.glb): HTTP ${response.status}`);
  }
  const buffer = await response.arrayBuffer();
  if (onProgress) onProgress(55);

  const gltf = await new GLTFLoader().parseAsync(buffer, '');
  if (onProgress) onProgress(80);

  gltf.scene.updateMatrixWorld(true);

  const rawMeshes: THREE.Mesh[] = [];
  const byName = new Map<string, THREE.Mesh>();

  gltf.scene.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      // Bake any node world transform directly into geometry
      const geo = obj.geometry.clone();
      geo.applyMatrix4(obj.matrixWorld);
      geo.computeBoundingBox();
      obj.geometry = geo;
      rawMeshes.push(obj);
      if (obj.name) {
        byName.set(obj.name.toLowerCase(), obj);
      }
    }
  });

  // 1. Verify orientation (+Z forward, +X skeleton left)
  const frontal = byName.get('frontal-bone');
  const occipital = byName.get('occipital-bone');
  if (frontal && occipital) {
    const fz = getCenter(frontal).z;
    const oz = getCenter(occipital).z;
    if (fz < oz) {
      const rotY = new THREE.Matrix4().makeRotationY(Math.PI);
      for (const m of rawMeshes) {
        m.geometry.applyMatrix4(rotY);
        m.geometry.computeBoundingBox();
      }
    }
  }

  // 2. Uniformly scale to 1.74m, floor at y=0, pelvis centered at (x=0, z=0)
  const totalBox = new THREE.Box3();
  for (const m of rawMeshes) {
    totalBox.union(getBox(m.geometry));
  }
  const rawH = Math.max(0.01, totalBox.max.y - totalBox.min.y);
  const scale = 1.74 / rawH;

  const leftHipBone = byName.get('left-hip-bone');
  const rightHipBone = byName.get('right-hip-bone');
  let pelvisX = 0;
  let pelvisZ = 0;
  if (leftHipBone && rightHipBone) {
    const cL = getCenter(leftHipBone);
    const cR = getCenter(rightHipBone);
    pelvisX = ((cL.x + cR.x) * 0.5) * scale;
    pelvisZ = ((cL.z + cR.z) * 0.5) * scale;
  }

  const normMatrix = new THREE.Matrix4()
    .makeTranslation(-pelvisX, -totalBox.min.y * scale, -pelvisZ)
    .multiply(new THREE.Matrix4().makeScale(scale, scale, scale));

  for (const m of rawMeshes) {
    m.geometry.applyMatrix4(normMatrix);
    m.geometry.computeBoundingBox();
    m.geometry.computeVertexNormals();
  }

  // 3. Measure exact anatomical joint pivots from normalized CT bones
  const getByName = (n: string) => byName.get(n);

  const l5s1 = getByName('intervertebral-disc-l5-s1');
  const t12l1 = getByName('intervertebral-disc-t12-l1');
  const c7t1 = getByName('intervertebral-disc-c7-t1');
  const sacrum = getByName('sacrum');

  const femurL = getByName('left-femur')!;
  const femurR = getByName('right-femur')!;
  const tibiaL = getByName('left-tibia')!;
  const tibiaR = getByName('right-tibia')!;
  const talusL = getByName('left-talus')!;
  const talusR = getByName('right-talus')!;

  const humerusL = getByName('left-humerus')!;
  const humerusR = getByName('right-humerus')!;
  const lunateL = getByName('left-lunate') ?? getByName('left-radius')!;
  const lunateR = getByName('right-lunate') ?? getByName('right-radius')!;

  // Femoral head pivots (top 11% medial half -> inside acetabulum)
  const hipPivotL = getBandCentroid(femurL, 0.90, 1.0, (vx, box) => vx < (box.min.x + box.max.x) * 0.5);
  const hipPivotR = getBandCentroid(femurR, 0.90, 1.0, (vx, box) => vx > (box.min.x + box.max.x) * 0.5);

  // Knee pivots (midpoint between distal femoral condyles and proximal tibial plateau)
  const kneePivotL = getBandCentroid(femurL, 0.0, 0.05).lerp(getBandCentroid(tibiaL, 0.95, 1.0), 0.5);
  const kneePivotR = getBandCentroid(femurR, 0.0, 0.05).lerp(getBandCentroid(tibiaR, 0.95, 1.0), 0.5);

  // Ankle pivots (center of talus)
  const anklePivotL = getCenter(talusL);
  const anklePivotR = getCenter(talusR);

  // Shoulder pivots (humeral head: top 10% medial half -> inside glenoid)
  const shoulderPivotL = getBandCentroid(
    humerusL,
    0.90,
    1.0,
    (vx, box) => vx < (box.min.x + box.max.x) * 0.52
  );
  const shoulderPivotR = getBandCentroid(
    humerusR,
    0.90,
    1.0,
    (vx, box) => vx > (box.min.x + box.max.x) * 0.48
  );

  // Elbow pivots (distal humeral trochlea/capitulum)
  const elbowPivotL = getBandCentroid(humerusL, 0.0, 0.06);
  const elbowPivotR = getBandCentroid(humerusR, 0.0, 0.06);

  // Wrist pivots
  const wristPivotL = lunateL.name.includes('lunate')
    ? getCenter(lunateL)
    : getBandCentroid(lunateL, 0.0, 0.07);
  const wristPivotR = lunateR.name.includes('lunate')
    ? getCenter(lunateR)
    : getBandCentroid(lunateR, 0.0, 0.07);

  const hipsPivot = new THREE.Vector3(
    0,
    (hipPivotL.y + hipPivotR.y) * 0.5 + 0.055,
    sacrum ? (getCenter(sacrum).z + hipPivotL.z) * 0.5 : (hipPivotL.z + hipPivotR.z) * 0.5
  );
  const spineLowerPivot = l5s1 ? getCenter(l5s1) : hipsPivot.clone().add(new THREE.Vector3(0, 0.08, -0.02));
  const spineUpperPivot = t12l1 ? getCenter(t12l1) : spineLowerPivot.clone().add(new THREE.Vector3(0, 0.16, 0));
  const neckPivot = c7t1 ? getCenter(c7t1) : spineUpperPivot.clone().add(new THREE.Vector3(0, 0.28, 0));

  const pivots: Record<JointId, THREE.Vector3> = {
    hips: hipsPivot,
    spineLower: spineLowerPivot,
    spineUpper: spineUpperPivot,
    neck: neckPivot,
    shoulderL: shoulderPivotL,
    shoulderR: shoulderPivotR,
    elbowL: elbowPivotL,
    elbowR: elbowPivotR,
    wristL: wristPivotL,
    wristR: wristPivotR,
    hipL: hipPivotL,
    hipR: hipPivotR,
    kneeL: kneePivotL,
    kneeR: kneePivotR,
    ankleL: anklePivotL,
    ankleR: anklePivotR,
  };

  // 4. Construct hierarchical THREE.Group skeleton
  const root = new THREE.Group();
  const joints = {} as Record<JointId, THREE.Group>;
  const jointMeshes = {} as Record<JointId, THREE.Mesh[]>;

  const initJoint = (id: JointId): THREE.Group => {
    const g = new THREE.Group();
    g.name = id;
    joints[id] = g;
    jointMeshes[id] = [];
    return g;
  };

  const hips = initJoint('hips');
  hips.position.copy(pivots.hips);
  root.add(hips);

  const attachChild = (id: JointId, parentId: JointId): THREE.Group => {
    const g = initJoint(id);
    g.position.copy(pivots[id]).sub(pivots[parentId]);
    joints[parentId].add(g);
    return g;
  };

  attachChild('spineLower', 'hips');
  attachChild('spineUpper', 'spineLower');
  attachChild('neck', 'spineUpper');

  attachChild('shoulderL', 'spineUpper');
  attachChild('elbowL', 'shoulderL');
  attachChild('wristL', 'elbowL');

  attachChild('shoulderR', 'spineUpper');
  attachChild('elbowR', 'shoulderR');
  attachChild('wristR', 'elbowR');

  attachChild('hipL', 'hips');
  attachChild('kneeL', 'hipL');
  attachChild('ankleL', 'kneeL');

  attachChild('hipR', 'hips');
  attachChild('kneeR', 'hipR');
  attachChild('ankleR', 'kneeR');

  const patellaL = new THREE.Group();
  patellaL.position.copy(pivots.kneeL).sub(pivots.hipL);
  joints.hipL.add(patellaL);

  const patellaR = new THREE.Group();
  patellaR.position.copy(pivots.kneeR).sub(pivots.hipR);
  joints.hipR.add(patellaR);

  // 5. Assign each of the 242 CT meshes to its joint group & translate geometry into local pivot space
  const translatedGeos = new WeakSet<THREE.BufferGeometry>();

  for (const mesh of rawMeshes) {
    const target = mapBoneNameToJoint(mesh.name);
    const isCartilage =
      mesh.name.includes('intervertebral-disc') || mesh.name.includes('costal-cartilage');
    const isDarkBone =
      mesh.name.includes('sacrum') ||
      mesh.name.includes('vertebra') ||
      mesh.name.includes('scapula') ||
      mesh.name.includes('hip-bone');

    const baseMat = isCartilage ? mats.cartilage : isDarkBone ? mats.boneDark : mats.bone;
    mesh.material = baseMat;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData.baseMaterial = baseMat;
    mesh.userData.selectableBone = true;
    mesh.userData.boneName = mesh.name;

    if (target === 'patellaL') {
      if (!translatedGeos.has(mesh.geometry)) {
        mesh.geometry.translate(-pivots.kneeL.x, -pivots.kneeL.y, -pivots.kneeL.z);
        translatedGeos.add(mesh.geometry);
      }
      mesh.userData.jointId = 'kneeL';
      patellaL.add(mesh);
      jointMeshes.kneeL.push(mesh);
    } else if (target === 'patellaR') {
      if (!translatedGeos.has(mesh.geometry)) {
        mesh.geometry.translate(-pivots.kneeR.x, -pivots.kneeR.y, -pivots.kneeR.z);
        translatedGeos.add(mesh.geometry);
      }
      mesh.userData.jointId = 'kneeR';
      patellaR.add(mesh);
      jointMeshes.kneeR.push(mesh);
    } else {
      const p = pivots[target];
      if (!translatedGeos.has(mesh.geometry)) {
        mesh.geometry.translate(-p.x, -p.y, -p.z);
        translatedGeos.add(mesh.geometry);
      }
      mesh.userData.jointId = target;
      joints[target].add(mesh);
      jointMeshes[target].push(mesh);
    }
  }

  // 6. Compute exact markers from normalized CT landmarks
  const addLocalMarker = (parent: THREE.Object3D, worldTarget: THREE.Vector3, parentWorld: THREE.Vector3) => {
    const obj = new THREE.Object3D();
    obj.position.copy(worldTarget).sub(parentWorld);
    parent.add(obj);
    return obj;
  };

  const calcL = getByName('left-calcaneus');
  const calcR = getByName('right-calcaneus');
  const toeMeshL = getByName('left-second-toe-distal-phalanx') ?? getByName('left-big-toe-distal-phalanx');
  const toeMeshR = getByName('right-second-toe-distal-phalanx') ?? getByName('right-big-toe-distal-phalanx');
  const palmMeshL = getByName('left-third-metacarpal-bone') ?? lunateL;
  const palmMeshR = getByName('right-third-metacarpal-bone') ?? lunateR;
  const parietalL = getByName('left-parietal-bone') ?? frontal;

  // Note: calcL geometry has ALREADY been translated to ankleL local space!
  const heelL = new THREE.Object3D();
  if (calcL) {
    const b = getBox(calcL.geometry);
    heelL.position.set((b.min.x + b.max.x) * 0.5, b.min.y, (b.min.z + b.max.z) * 0.5);
  } else {
    heelL.position.set(0, -pivots.ankleL.y, -0.05);
  }
  joints.ankleL.add(heelL);

  const heelR = new THREE.Object3D();
  if (calcR) {
    const b = getBox(calcR.geometry);
    heelR.position.set((b.min.x + b.max.x) * 0.5, b.min.y, (b.min.z + b.max.z) * 0.5);
  } else {
    heelR.position.set(0, -pivots.ankleR.y, -0.05);
  }
  joints.ankleR.add(heelR);

  const toeL = new THREE.Object3D();
  if (toeMeshL) {
    const b = getBox(toeMeshL.geometry);
    toeL.position.set((b.min.x + b.max.x) * 0.5, b.min.y, b.max.z);
  } else {
    toeL.position.set(0, -pivots.ankleL.y, 0.15);
  }
  joints.ankleL.add(toeL);

  const toeR = new THREE.Object3D();
  if (toeMeshR) {
    const b = getBox(toeMeshR.geometry);
    toeR.position.set((b.min.x + b.max.x) * 0.5, b.min.y, b.max.z);
  } else {
    toeR.position.set(0, -pivots.ankleR.y, 0.15);
  }
  joints.ankleR.add(toeR);

  const palmL = new THREE.Object3D();
  if (palmMeshL) {
    const c = getCenter(palmMeshL);
    palmL.position.copy(c);
  } else {
    palmL.position.set(0, -0.075, 0.01);
  }
  joints.wristL.add(palmL);

  const palmR = new THREE.Object3D();
  if (palmMeshR) {
    const c = getCenter(palmMeshR);
    palmR.position.copy(c);
  } else {
    palmR.position.set(0, -0.075, 0.01);
  }
  joints.wristR.add(palmR);

  const headTop = new THREE.Object3D();
  if (parietalL) {
    const b = getBox(parietalL.geometry);
    headTop.position.set(0, b.max.y, 0);
  } else {
    headTop.position.set(0, 0.30, 0);
  }
  joints.neck.add(headTop);

  // Midpoint markers for CoM
  const thighMidL = addLocalMarker(joints.hipL, pivots.hipL.clone().lerp(pivots.kneeL, 0.5), pivots.hipL);
  const thighMidR = addLocalMarker(joints.hipR, pivots.hipR.clone().lerp(pivots.kneeR, 0.5), pivots.hipR);
  const shinMidL = addLocalMarker(joints.kneeL, pivots.kneeL.clone().lerp(pivots.ankleL, 0.5), pivots.kneeL);
  const shinMidR = addLocalMarker(joints.kneeR, pivots.kneeR.clone().lerp(pivots.ankleR, 0.5), pivots.kneeR);
  const upperArmMidL = addLocalMarker(
    joints.shoulderL,
    pivots.shoulderL.clone().lerp(pivots.elbowL, 0.5),
    pivots.shoulderL
  );
  const upperArmMidR = addLocalMarker(
    joints.shoulderR,
    pivots.shoulderR.clone().lerp(pivots.elbowR, 0.5),
    pivots.shoulderR
  );

  // High-bar squat rack anchor on upper spine (behind C7/T1 upper traps)
  const barRackLocal = new THREE.Object3D();
  barRackLocal.position.copy(pivots.neck).sub(pivots.spineUpper).add(new THREE.Vector3(0, -0.025, -0.068));
  joints.spineUpper.add(barRackLocal);

  // 7. Compute Rest Metrics for exact Closed-Chain 2-Bone IK
  const thighVecL = pivots.kneeL.clone().sub(pivots.hipL);
  const thighVecR = pivots.kneeR.clone().sub(pivots.hipR);
  const shinVecL = pivots.ankleL.clone().sub(pivots.kneeL);
  const shinVecR = pivots.ankleR.clone().sub(pivots.kneeR);
  const uArmVecL = pivots.elbowL.clone().sub(pivots.shoulderL);
  const uArmVecR = pivots.elbowR.clone().sub(pivots.shoulderR);
  const fArmVecL = pivots.wristL.clone().sub(pivots.elbowL);
  const fArmVecR = pivots.wristR.clone().sub(pivots.elbowR);

  const rest: SkeletonRestMetrics = {
    pivots,
    thighLenL: thighVecL.length(),
    thighLenR: thighVecR.length(),
    shinLenL: shinVecL.length(),
    shinLenR: shinVecR.length(),
    upperArmLenL: uArmVecL.length(),
    upperArmLenR: uArmVecR.length(),
    forearmLenL: fArmVecL.length(),
    forearmLenR: fArmVecR.length(),
    ankleHeight: (pivots.ankleL.y + pivots.ankleR.y) * 0.5,
    palmDistFromWristL: palmL.position.length(),
    palmDistFromWristR: palmR.position.length(),
    restDirs: {
      thighL: thighVecL.clone().normalize(),
      thighR: thighVecR.clone().normalize(),
      shinL: shinVecL.clone().normalize(),
      shinR: shinVecR.clone().normalize(),
      upperArmL: uArmVecL.clone().normalize(),
      upperArmR: uArmVecR.clone().normalize(),
      forearmL: fArmVecL.clone().normalize(),
      forearmR: fArmVecR.clone().normalize(),
    },
  };

  // 8. Anatomical target muscle highlights aligned to CT pivots
  const muscleGroups: Record<string, THREE.Group[]> = {};
  const addMuscleMesh = (
    name: string,
    parent: THREE.Object3D,
    geo: THREE.BufferGeometry,
    pos: THREE.Vector3,
    rot: [number, number, number],
    scaleVec: [number, number, number]
  ) => {
    if (!muscleGroups[name]) muscleGroups[name] = [];
    const grp = new THREE.Group();
    const mesh = new THREE.Mesh(geo, mats.muscleIdle);
    mesh.position.copy(pos);
    mesh.rotation.set(...rot);
    mesh.scale.set(...scaleVec);
    mesh.renderOrder = 2;
    grp.add(mesh);
    grp.visible = false;
    parent.add(grp);
    muscleGroups[name].push(grp);
  };

  for (const side of [1, -1]) {
    const hJoint = side === 1 ? joints.hipL : joints.hipR;
    const hPiv = side === 1 ? pivots.hipL : pivots.hipR;
    const kPiv = side === 1 ? pivots.kneeL : pivots.kneeR;
    const tMid = kPiv.clone().sub(hPiv).multiplyScalar(0.5);

    addMuscleMesh(
      '股四头肌',
      hJoint,
      new THREE.CapsuleGeometry(0.044, 0.23, 6, 12),
      tMid.clone().add(new THREE.Vector3(0, 0, 0.032)),
      [0, 0, 0],
      [1.05, 1, 0.85]
    );
    addMuscleMesh(
      '腘绳肌',
      hJoint,
      new THREE.CapsuleGeometry(0.040, 0.22, 6, 12),
      tMid.clone().add(new THREE.Vector3(0, 0, -0.032)),
      [0, 0, 0],
      [1.0, 1, 0.82]
    );
    addMuscleMesh(
      '臀大肌',
      joints.hips,
      new THREE.SphereGeometry(0.068, 12, 10),
      new THREE.Vector3(side * 0.072, -0.055, -0.078),
      [0.2, 0, 0],
      [1.05, 1.05, 0.72]
    );

    const sJoint = side === 1 ? joints.shoulderL : joints.shoulderR;
    const sPiv = side === 1 ? pivots.shoulderL : pivots.shoulderR;
    const ePiv = side === 1 ? pivots.elbowL : pivots.elbowR;
    const aMid = ePiv.clone().sub(sPiv).multiplyScalar(0.5);

    addMuscleMesh(
      '三角肌',
      sJoint,
      new THREE.SphereGeometry(0.045, 12, 10),
      new THREE.Vector3(side * 0.01, -0.025, 0),
      [0, 0, 0],
      [0.95, 1.35, 0.95]
    );
    addMuscleMesh(
      '肱二头肌',
      sJoint,
      new THREE.CapsuleGeometry(0.024, 0.14, 6, 10),
      aMid.clone().add(new THREE.Vector3(0, 0, 0.024)),
      [0, 0, 0],
      [1, 1, 0.85]
    );
    addMuscleMesh(
      '肱三头肌',
      sJoint,
      new THREE.CapsuleGeometry(0.025, 0.14, 6, 10),
      aMid.clone().add(new THREE.Vector3(0, 0, -0.024)),
      [0, 0, 0],
      [1, 1, 0.85]
    );

    const sTop = pivots.neck.clone().sub(pivots.spineUpper);
    addMuscleMesh(
      '胸大肌',
      joints.spineUpper,
      new THREE.SphereGeometry(0.068, 12, 10),
      new THREE.Vector3(side * 0.072, sTop.y - 0.085, 0.10),
      [0, side * -0.25, 0],
      [1.22, 0.82, 0.42]
    );
    addMuscleMesh(
      '背阔肌',
      joints.spineUpper,
      new THREE.SphereGeometry(0.078, 12, 10),
      new THREE.Vector3(side * 0.088, sTop.y - 0.15, -0.078),
      [0, side * 0.3, side * 0.2],
      [0.95, 1.45, 0.40]
    );
  }

  addMuscleMesh(
    '核心肌群',
    joints.spineLower,
    new THREE.CapsuleGeometry(0.058, 0.15, 6, 12),
    new THREE.Vector3(0, 0.10, 0.065),
    [0, 0, 0],
    [1.35, 1, 0.55]
  );

  // 9. Equipment props
  const dumbbellL = buildDumbbell(mats);
  dumbbellL.visible = false;
  palmL.add(dumbbellL);

  const dumbbellR = buildDumbbell(mats);
  dumbbellR.visible = false;
  palmR.add(dumbbellR);

  const barbell = buildBarbell(mats);
  barbell.visible = false;

  if (onProgress) onProgress(100);

  return {
    root,
    joints,
    patellaL,
    patellaR,
    jointMeshes,
    markers: {
      heelL,
      toeL,
      heelR,
      toeR,
      palmL,
      palmR,
      headTop,
      thighMidL,
      thighMidR,
      shinMidL,
      shinMidR,
      upperArmMidL,
      upperArmMidR,
      barRackLocal,
    },
    rest,
    muscleGroups,
    dumbbellL,
    dumbbellR,
    barbell,
  };
}
