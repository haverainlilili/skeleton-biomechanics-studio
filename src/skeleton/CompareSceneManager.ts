import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  CompareCameraPreset,
  CompareClipSummary,
  CompareFaultDeltas,
  CompareLayoutMode,
  CompareTelemetrySnapshot,
  EffectiveFaultAngles,
  ExerciseCategory,
  MhrClipEntry,
  MhrMeshManifest,
  MhrMotionManifest,
  MhrVisualMode,
  OpenSimClip,
  OpenSimFrameCoords,
  OpenSimMotionBundle,
} from '../types/compare';
import { RecordableScene } from '../utils/videoRecorder';
import { BoneMaterialSet, createBoneMaterialSet, disposeBoneMaterialSet } from './BoneMaterials';
import { MhrToSmplxConverter, SmplxPosePacket } from './MhrToSmplx';

export interface CompareSceneCallbacks {
  onReady?: (clips: CompareClipSummary[]) => void;
  onError?: (message: string) => void;
}

const DEFAULT_FAULTS: CompareFaultDeltas = {
  kneeValgusDeg: 0,
  lumbarFlexDeg: 0,
  heelLiftDeg: 0,
  trunkLeanDeg: 0,
  hipShiftDeg: 0,
  elbowFlareDeg: 0,
  shoulderShrugDeg: 0,
  dynamicCoupling: true,
};

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function inferClipMeta(clip: OpenSimClip): { category: ExerciseCategory; exerciseType: string } {
  const rawId = `${clip.id} ${clip.name} ${clip.enName ?? ''}`.toLowerCase();
  let exerciseType = clip.exerciseType ?? '';
  if (!exerciseType) {
    if (/pushup|plank|俯卧撑|平板/.test(rawId)) exerciseType = 'pushup';
    else if (/arm_raise|overhead|press|过头|推举/.test(rawId)) exerciseType = 'overhead';
    else if (/abduction|scaption|lateral_raise|raise|侧平举|外展/.test(rawId)) exerciseType = 'raise';
    else if (/lunge|箭步|弓步/.test(rawId)) exerciseType = 'lunge';
    else if (/deadlift|hinge|good_morning|硬拉/.test(rawId)) exerciseType = 'hinge';
    else if (/jack|开合跳/.test(rawId)) exerciseType = 'jumping_jack';
    else if (/jump|drop|纵跳|跳深/.test(rawId)) exerciseType = 'jump';
    else if (/rotation|twist|转体/.test(rawId)) exerciseType = 'rotation';
    else if (/walk|gait|hurdle|步态|跨栏/.test(rawId) || clip.isWalking) exerciseType = 'gait';
    else if (/squat|sit_to_stand|深蹲|坐立/.test(rawId)) exerciseType = 'squat';
    else exerciseType = 'squat';
  }

  let category: ExerciseCategory | undefined = clip.category;
  if (category !== '下肢' && category !== '上肢' && category !== '核心与全身') {
    if (['pushup', 'overhead', 'raise'].includes(exerciseType)) {
      category = '上肢';
    } else if (['gait', 'jumping_jack', 'rotation'].includes(exerciseType)) {
      category = '核心与全身';
    } else {
      category = '下肢';
    }
  }
  return { category, exerciseType };
}

export class CompareSceneManager implements RecordableScene {
  private readonly container: HTMLElement;
  private readonly hudCanvas: HTMLCanvasElement;
  private readonly hudCtx: CanvasRenderingContext2D;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly mats: BoneMaterialSet;
  private readonly callbacks: CompareSceneCallbacks;

  // Scheme 1: OpenSim 4.6
  private readonly osimGroup = new THREE.Group();
  private osimBundle: OpenSimMotionBundle | null = null;
  private osimPivots: Record<string, THREE.Group> = {};
  private osimPedestal: THREE.Mesh;
  private readonly osimFootMarkers = new THREE.Group();
  private calcnMarkerR: THREE.Mesh;
  private calcnMarkerL: THREE.Mesh;

  // Scheme 3: Meta MHR v1.2
  private readonly mhrGroup = new THREE.Group();
  private mhrPedestal: THREE.Mesh;
  private mhrManifest: MhrMeshManifest | null = null;
  private mhrMotionManifest: MhrMotionManifest | null = null;
  private mhrMotionData: Float32Array | null = null;
  private mhrBones: THREE.Bone[] = [];
  private mhrBoneByName: Record<string, THREE.Bone> = {};
  private mhrSkinnedMesh: THREE.SkinnedMesh | null = null;
  private mhrSkinMat: THREE.MeshPhysicalMaterial | null = null;
  private mhrJointInstances: THREE.InstancedMesh | null = null;
  private mhrBoneInstances: THREE.InstancedMesh | null = null;
  private mhrBonePairs: [number, number][] = [];
  private mhrBodyIndices: number[] = [];
  private mhrToSmplx: MhrToSmplxConverter | null = null;

  // State
  private ready = false;
  private disposed = false;
  private rafId = 0;
  private activeClipId = 'opensim_squat';
  private normalizedTime = 0;
  private layout: CompareLayoutMode = 'side-by-side';
  private mhrVisual: MhrVisualMode = 'hybrid';
  private showFootMarkers = true;
  private showGroundRings = true;
  private showHudLabels = true;
  private faults: CompareFaultDeltas = { ...DEFAULT_FAULTS };
  private lastEffectiveFaults: EffectiveFaultAngles | null = null;
  private activeFaultVariantId: string | null = null;
  private faultBlendAlpha = 1.0;

  private camAnimActive = false;
  private readonly camTargetPos = new THREE.Vector3();
  private readonly camTargetLook = new THREE.Vector3(0, 0.92, 0);

  private readonly tmpPosA = new THREE.Vector3();
  private readonly tmpPosB = new THREE.Vector3();
  private readonly tmpPosC = new THREE.Vector3();
  private readonly tmpPosD = new THREE.Vector3();
  private readonly tmpQuatA = new THREE.Quaternion();
  private readonly tmpQuatB = new THREE.Quaternion();
  private readonly tmpQuatC = new THREE.Quaternion();
  private readonly tmpQuatD = new THREE.Quaternion();
  private readonly tmpQuatE = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpDeltaQ = new THREE.Quaternion();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpInvRoot = new THREE.Matrix4();
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly resizeObserver: ResizeObserver;

  constructor(container: HTMLElement, hudCanvas: HTMLCanvasElement, callbacks: CompareSceneCallbacks) {
    this.container = container;
    this.hudCanvas = hudCanvas;
    this.hudCtx = hudCanvas.getContext('2d')!;
    this.callbacks = callbacks;

    const width = Math.max(300, container.clientWidth);
    const height = Math.max(300, container.clientHeight);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1018);
    this.scene.fog = new THREE.Fog(0x0b1018, 8.5, 22);

    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.08, 45);
    this.camera.position.set(0, 1.48, 3.9);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0.92, 0);
    this.controls.minDistance = 0.65;
    this.controls.maxDistance = 7.5;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.addEventListener('start', () => {
      this.camAnimActive = false;
    });

    const hemi = new THREE.HemisphereLight(0xd8ebff, 0x1a2232, 0.92);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff6ea, 2.2);
    keyLight.position.set(2.5, 4.6, 3.2);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 14;
    keyLight.shadow.camera.left = -2.4;
    keyLight.shadow.camera.right = 2.4;
    keyLight.shadow.camera.top = 2.6;
    keyLight.shadow.camera.bottom = -0.8;
    keyLight.shadow.bias = -0.0005;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 1.05);
    rimLight.position.set(-2.8, 3.0, -2.5);
    this.scene.add(rimLight);

    const fillLight = new THREE.DirectionalLight(0xfff1de, 0.6);
    fillLight.position.set(0, 1.4, 3.6);
    this.scene.add(fillLight);

    const floorGeo = new THREE.CircleGeometry(4.2, 64);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x111722,
      roughness: 0.88,
      metalness: 0.08,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this.scene.add(floor);

    const grid = new THREE.GridHelper(8, 32, 0x26415e, 0x182232);
    grid.position.y = 0.001;
    this.scene.add(grid);

    this.mats = createBoneMaterialSet();

    this.osimPedestal = new THREE.Mesh(
      new THREE.RingGeometry(0.38, 0.42, 48),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.55 })
    );
    this.osimPedestal.rotation.x = -Math.PI / 2;
    this.osimPedestal.position.y = 0.003;
    this.osimGroup.add(this.osimPedestal);

    this.mhrPedestal = new THREE.Mesh(
      new THREE.RingGeometry(0.38, 0.42, 48),
      new THREE.MeshBasicMaterial({ color: 0xa78bfa, side: THREE.DoubleSide, transparent: true, opacity: 0.55 })
    );
    this.mhrPedestal.rotation.x = -Math.PI / 2;
    this.mhrPedestal.position.y = 0.003;
    this.mhrGroup.add(this.mhrPedestal);

    const ringGeo = new THREE.RingGeometry(0.055, 0.075, 24);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
    });
    this.calcnMarkerR = new THREE.Mesh(ringGeo, ringMat);
    this.calcnMarkerR.rotation.x = -Math.PI / 2;
    this.calcnMarkerL = new THREE.Mesh(ringGeo, ringMat);
    this.calcnMarkerL.rotation.x = -Math.PI / 2;
    this.osimFootMarkers.add(this.calcnMarkerR, this.calcnMarkerL);
    this.osimGroup.add(this.osimFootMarkers);

    this.scene.add(this.osimGroup);
    this.scene.add(this.mhrGroup);
    this.applyLayoutPositions();

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
    this.handleResize();
    this.setCameraPreset('threeQuarter');
    this.camera.position.copy(this.camTargetPos);
    this.controls.target.copy(this.camTargetLook);
    this.camAnimActive = false;

    this.loadAssets();
    this.startLoop();
  }

  private async loadAssets(): Promise<void> {
    try {
      const gltfLoader = new GLTFLoader();
      const [osimGltf, osimBundle, mhrManifest, mhrMeshBuf, mhrMotionsManifest, mhrMotionsBuf] =
        await Promise.all([
          gltfLoader.loadAsync('/models/opensim-skeleton.glb'),
          fetch('/models/opensim-motions.json').then((r) => {
            if (!r.ok) throw new Error('OpenSim 动作数据加载失败');
            return r.json() as Promise<OpenSimMotionBundle>;
          }),
          fetch('/models/mhr-mesh.json').then((r) => {
            if (!r.ok) throw new Error('MHR 网格清单加载失败');
            return r.json() as Promise<MhrMeshManifest>;
          }),
          fetch('/models/mhr-mesh.bin').then((r) => {
            if (!r.ok) throw new Error('MHR 网格二进制加载失败');
            return r.arrayBuffer();
          }),
          fetch('/models/mhr-motions.json').then((r) => {
            if (!r.ok) throw new Error('MHR 动作清单加载失败');
            return r.json() as Promise<MhrMotionManifest>;
          }),
          fetch('/models/mhr-motions.bin').then((r) => {
            if (!r.ok) throw new Error('MHR 动作二进制加载失败');
            return r.arrayBuffer();
          }),
        ]);

      if (this.disposed) return;

      this.buildOpenSimRig(osimGltf.scene, osimBundle);
      this.buildMhrRig(mhrManifest, mhrMeshBuf, mhrMotionsManifest, mhrMotionsBuf);

      this.ready = true;
      const standardClips = osimBundle.clips.filter((c) => !c.isFaultVariant);
      const firstClipId = standardClips[0]?.id ?? osimBundle.clips[0]?.id ?? 'opensim_squat';
      this.setClip(firstClipId);
      this.setFrame(0);

      const clipList: CompareClipSummary[] = standardClips.map((c) => {
        const meta = inferClipMeta(c);
        return {
          id: c.id,
          name: c.name,
          enName: c.enName,
          sourceLabel: c.sourceLabel,
          description: c.description,
          duration: c.duration,
          isWalking: c.isWalking,
          isAirborne: Boolean(c.isAirborne),
          license: c.license,
          category: meta.category,
          exerciseType: meta.exerciseType,
          frameCount: c.frameCount,
          maxKneeFlexDeg: c.metrics?.maxKneeFlexDeg ?? 0,
          faultVariants: c.faultVariants ?? [],
        };
      });
      this.callbacks.onReady?.(clipList);
    } catch (err) {
      if (this.disposed) return;
      this.callbacks.onError?.(err instanceof Error ? err.message : '模型或动作资源加载失败');
    }
  }

  private buildOpenSimRig(sceneRoot: THREE.Object3D, bundle: OpenSimMotionBundle): void {
    this.osimBundle = bundle;
    const pivots: Record<string, THREE.Group> = {};
    const sourceNodes: Record<string, THREE.Object3D> = {};
    const osimBoneMat = this.mats.bone.clone();
    osimBoneMat.side = THREE.DoubleSide;
    const osimPatellaMat = this.mats.cartilage.clone();
    osimPatellaMat.side = THREE.DoubleSide;

    sceneRoot.traverse((obj) => {
      if (obj.name && obj.name in bundle.parentMap) {
        sourceNodes[obj.name] = obj;
      }
    });

    for (const bname of Object.keys(bundle.parentMap)) {
      const grp = new THREE.Group();
      grp.name = bname;
      pivots[bname] = grp;

      const src = sourceNodes[bname];
      if (src) {
        const meshes: THREE.Mesh[] = [];
        src.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            meshes.push(child as THREE.Mesh);
          }
        });
        for (const m of meshes) {
          const geo = m.geometry;
          if (!geo.attributes.normal) {
            geo.computeVertexNormals();
          }
          if (!geo.attributes.uv) {
            const pos = geo.attributes.position;
            const uvs = new Float32Array(pos.count * 2);
            for (let i = 0; i < pos.count; i++) {
              const x = pos.getX(i);
              const y = pos.getY(i);
              const z = pos.getZ(i);
              uvs[i * 2] = (x + z) * 4.5 + 0.5;
              uvs[i * 2 + 1] = y * 4.5 + 0.5;
            }
            geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
          }
          m.material = bname.startsWith('patella') ? osimPatellaMat : osimBoneMat;
          m.castShadow = true;
          m.receiveShadow = true;
          grp.add(m);
        }
      }
    }

    for (const [bname, parentName] of Object.entries(bundle.parentMap)) {
      if (parentName && pivots[parentName]) {
        pivots[parentName].add(pivots[bname]);
      } else {
        this.osimGroup.add(pivots[bname]);
      }
    }
    this.osimPivots = pivots;
  }

  private buildMhrRig(
    manifest: MhrMeshManifest,
    meshBuf: ArrayBuffer,
    motionsManifest: MhrMotionManifest,
    motionsBuf: ArrayBuffer
  ): void {
    this.mhrManifest = manifest;
    this.mhrMotionManifest = motionsManifest;
    this.mhrMotionData = new Float32Array(motionsBuf);
    this.mhrBonePairs = manifest.bodyBonePairs;

    const { offsets } = manifest;
    const positions = new Float32Array(meshBuf, offsets.positions.offset, offsets.positions.length);
    const normals = new Float32Array(meshBuf, offsets.normals.offset, offsets.normals.length);
    const indices = new Uint32Array(meshBuf, offsets.indices.offset, offsets.indices.length);
    const skinIndices = new Uint16Array(meshBuf, offsets.skinIndices.offset, offsets.skinIndices.length);
    const skinWeights = new Float32Array(meshBuf, offsets.skinWeights.offset, offsets.skinWeights.length);
    const ibmRaw = new Float32Array(
      meshBuf,
      offsets.inverseBindMatrices.offset,
      offsets.inverseBindMatrices.length
    );

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geo.setIndex(new THREE.BufferAttribute(indices, 1));
    geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
    geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));

    const bones: THREE.Bone[] = [];
    const boneByName: Record<string, THREE.Bone> = {};
    const boneInverses: THREE.Matrix4[] = [];
    for (let j = 0; j < manifest.jointCount; j++) {
      const bone = new THREE.Bone();
      bone.name = manifest.jointNames[j];
      bones.push(bone);
      boneByName[bone.name] = bone;
      boneInverses.push(new THREE.Matrix4().fromArray(ibmRaw, j * 16));
    }
    this.mhrBoneByName = boneByName;

    for (let j = 0; j < manifest.jointCount; j++) {
      const p = manifest.jointParents[j];
      if (p >= 0 && p < bones.length) {
        bones[p].add(bones[j]);
      } else {
        this.mhrGroup.add(bones[j]);
      }
    }

    this.mhrSkinMat = new THREE.MeshPhysicalMaterial({
      color: 0xa5b4fc,
      roughness: 0.45,
      metalness: 0.05,
      clearcoat: 0.2,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const skinned = new THREE.SkinnedMesh(geo, this.mhrSkinMat);
    skinned.castShadow = true;
    skinned.receiveShadow = true;
    skinned.frustumCulled = false;
    const skeleton = new THREE.Skeleton(bones, boneInverses);
    skinned.bind(skeleton, new THREE.Matrix4());
    this.mhrGroup.add(skinned);

    this.mhrBones = bones;
    this.mhrSkinnedMesh = skinned;
    this.mhrToSmplx = new MhrToSmplxConverter(manifest, boneInverses);

    // Collect major non-facial/non-twist joint indices for clean internal articulated skeleton rendering
    const bodyIdxSet = new Set<number>();
    for (const [a, b] of this.mhrBonePairs) {
      bodyIdxSet.add(a);
      bodyIdxSet.add(b);
    }
    this.mhrBodyIndices = Array.from(bodyIdxSet).sort((a, b) => a - b);

    const sphereGeo = new THREE.SphereGeometry(0.0135, 12, 10);
    const sphereMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.28,
      roughness: 0.3,
      metalness: 0.25,
    });
    this.mhrJointInstances = new THREE.InstancedMesh(sphereGeo, sphereMat, this.mhrBodyIndices.length);
    this.mhrJointInstances.frustumCulled = false;
    this.mhrGroup.add(this.mhrJointInstances);

    const cylGeo = new THREE.CylinderGeometry(0.0085, 0.0085, 1.0, 10);
    const cylMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.42,
      metalness: 0.12,
    });
    this.mhrBoneInstances = new THREE.InstancedMesh(cylGeo, cylMat, this.mhrBonePairs.length);
    this.mhrBoneInstances.frustumCulled = false;
    this.mhrBoneInstances.castShadow = true;
    this.mhrGroup.add(this.mhrBoneInstances);

    this.applyMhrVisualMode();
  }

  public isReady(): boolean {
    return this.ready;
  }

  public getSmplxPosePacket(): SmplxPosePacket | null {
    if (!this.ready || !this.mhrToSmplx || this.mhrBones.length === 0) return null;
    return this.mhrToSmplx.extract(this.mhrGroup, this.mhrBones);
  }

  public getCameraOrbitState(): { azimuthDeg: number; elevationDeg: number; distance: number } {
    const offset = this.tmpVecA.subVectors(this.camera.position, this.controls.target);
    const dist = Math.max(0.4, offset.length());
    const elevRad = Math.asin(THREE.MathUtils.clamp(offset.y / dist, -0.99, 0.99));
    const azimRad = Math.atan2(offset.x, offset.z);
    return {
      azimuthDeg: THREE.MathUtils.radToDeg(azimRad),
      elevationDeg: THREE.MathUtils.radToDeg(elevRad),
      distance: dist,
    };
  }

  public setClip(clipId: string): void {
    this.activeClipId = clipId;
    this.activeFaultVariantId = null;
    this.setFrame(this.normalizedTime);
  }

  public setRealFaultVariant(faultClipId: string | null, blendAlpha: number): CompareTelemetrySnapshot | null {
    this.activeFaultVariantId = faultClipId;
    this.faultBlendAlpha = THREE.MathUtils.clamp(blendAlpha, 0, 1);
    if (this.ready) {
      return this.setFrame(this.normalizedTime);
    }
    return null;
  }

  public setLayout(mode: CompareLayoutMode, immediate = false): void {
    this.layout = mode;
    this.applyLayoutPositions();
    if (mode === 'side-by-side') {
      this.setCameraPreset('threeQuarter', immediate);
    } else if (mode === 'overlay' || mode === 'opensim-only' || mode === 'mhr-only') {
      this.camTargetLook.set(0, 0.9, 0);
      this.camTargetPos.set(1.75, 1.38, 3.05);
      if (immediate) {
        this.camera.position.copy(this.camTargetPos);
        this.controls.target.copy(this.camTargetLook);
        this.camAnimActive = false;
        this.controls.update();
      } else {
        this.camAnimActive = true;
      }
    }
  }

  public setMhrVisualMode(mode: MhrVisualMode): void {
    this.mhrVisual = mode;
    this.applyMhrVisualMode();
  }

  public setShowFootMarkers(show: boolean): void {
    this.showFootMarkers = show;
    this.osimFootMarkers.visible = show;
  }

  public setShowGroundRings(show: boolean): void {
    this.showGroundRings = show;
    this.applyLayoutPositions();
  }

  public setShowHudLabels(show: boolean): void {
    this.showHudLabels = show;
  }

  public setFaults(faults: CompareFaultDeltas): CompareTelemetrySnapshot | null {
    this.faults = { ...faults };
    if (this.ready) {
      return this.setFrame(this.normalizedTime);
    }
    return null;
  }

  private applyLayoutPositions(): void {
    if (this.layout === 'side-by-side') {
      this.osimGroup.visible = true;
      this.mhrGroup.visible = true;
      this.osimGroup.position.set(-0.68, 0, 0);
      this.mhrGroup.position.set(0.68, 0, 0);
      this.osimPedestal.visible = this.showGroundRings;
      this.mhrPedestal.visible = this.showGroundRings;
    } else if (this.layout === 'overlay') {
      this.osimGroup.visible = true;
      this.mhrGroup.visible = true;
      this.osimGroup.position.set(0, 0, 0);
      this.mhrGroup.position.set(0, 0, 0);
      this.osimPedestal.visible = this.showGroundRings;
      this.mhrPedestal.visible = false;
    } else if (this.layout === 'opensim-only') {
      this.osimGroup.visible = true;
      this.mhrGroup.visible = false;
      this.osimGroup.position.set(0, 0, 0);
      this.osimPedestal.visible = this.showGroundRings;
    } else {
      this.osimGroup.visible = false;
      this.mhrGroup.visible = true;
      this.mhrGroup.position.set(0, 0, 0);
      this.mhrPedestal.visible = this.showGroundRings;
    }
  }

  private applyMhrVisualMode(): void {
    if (!this.mhrSkinnedMesh || !this.mhrSkinMat || !this.mhrJointInstances || !this.mhrBoneInstances) {
      return;
    }
    if (this.mhrVisual === 'hybrid') {
      this.mhrSkinnedMesh.visible = true;
      this.mhrSkinMat.opacity = 0.34;
      this.mhrSkinMat.transparent = true;
      this.mhrSkinMat.depthWrite = false;
      this.mhrJointInstances.visible = true;
      this.mhrBoneInstances.visible = true;
    } else if (this.mhrVisual === 'skeleton') {
      this.mhrSkinnedMesh.visible = false;
      this.mhrJointInstances.visible = true;
      this.mhrBoneInstances.visible = true;
    } else {
      this.mhrSkinnedMesh.visible = true;
      this.mhrSkinMat.opacity = 1.0;
      this.mhrSkinMat.transparent = false;
      this.mhrSkinMat.depthWrite = true;
      this.mhrJointInstances.visible = false;
      this.mhrBoneInstances.visible = false;
    }
    this.mhrSkinMat.needsUpdate = true;
  }

  public setCameraPreset(preset: CompareCameraPreset, immediate = false): void {
    const wide = this.layout === 'side-by-side';
    const aspect = Math.max(0.45, this.camera.aspect || 1.0);
    const wideFit = wide && aspect < 1.05 ? Math.min(1.9, 1.08 / aspect) : 1.0;

    if (preset === 'front') {
      this.camTargetLook.set(0, 0.9, 0);
      this.camTargetPos.set(0, wide ? 1.15 : 1.05, (wide ? 3.85 : 3.05) * wideFit);
    } else if (preset === 'threeQuarter') {
      this.camTargetLook.set(0, 0.92, 0);
      this.camTargetPos.set((wide ? 1.35 : 1.75) * wideFit, 1.48, (wide ? 3.65 : 3.05) * wideFit);
    } else if (preset === 'side') {
      this.camTargetLook.set(0, 0.9, 0);
      this.camTargetPos.set(wide ? 3.9 : 3.15, wide ? 1.15 : 1.05, wide ? 0.15 : 0);
    } else if (preset === 'back') {
      this.camTargetLook.set(0, 0.9, 0);
      this.camTargetPos.set(0, wide ? 1.15 : 1.05, -(wide ? 3.85 : 3.05) * wideFit);
    } else {
      // 'feet': close low angle to inspect foot contact & heel stability across both engines
      this.camTargetLook.set(0, 0.16, 0.04);
      this.camTargetPos.set((wide ? 0.55 : 0.72) * wideFit, 0.36, (wide ? 2.25 : 1.35) * wideFit);
    }

    if (immediate) {
      this.camera.position.copy(this.camTargetPos);
      this.controls.target.copy(this.camTargetLook);
      this.camAnimActive = false;
      this.controls.update();
    } else {
      this.camAnimActive = true;
    }
  }

  private getActiveOpenSimClip(): OpenSimClip | null {
    if (!this.osimBundle) return null;
    return this.osimBundle.clips.find((c) => c.id === this.activeClipId) ?? this.osimBundle.clips[0] ?? null;
  }

  private getOpenSimClipById(id: string | null): OpenSimClip | null {
    if (!this.osimBundle || !id) return null;
    return this.osimBundle.clips.find((c) => c.id === id) ?? null;
  }

  private getActiveMhrClip(): MhrClipEntry | null {
    if (!this.mhrMotionManifest) return null;
    return (
      this.mhrMotionManifest.clips.find((c) => c.id === this.activeClipId) ??
      this.mhrMotionManifest.clips[0] ??
      null
    );
  }

  private getMhrClipById(id: string | null): MhrClipEntry | null {
    if (!this.mhrMotionManifest || !id) return null;
    return this.mhrMotionManifest.clips.find((c) => c.id === id) ?? null;
  }

  private interpolateCoords(fr0: OpenSimFrameCoords, fr1: OpenSimFrameCoords, alpha: number): OpenSimFrameCoords {
    return {
      pelvisTilt: THREE.MathUtils.lerp(fr0.pelvisTilt, fr1.pelvisTilt, alpha),
      hipFlexR: THREE.MathUtils.lerp(fr0.hipFlexR, fr1.hipFlexR, alpha),
      hipFlexL: THREE.MathUtils.lerp(fr0.hipFlexL, fr1.hipFlexL, alpha),
      hipAddR: THREE.MathUtils.lerp(fr0.hipAddR, fr1.hipAddR, alpha),
      hipAddL: THREE.MathUtils.lerp(fr0.hipAddL, fr1.hipAddL, alpha),
      kneeFlexR: THREE.MathUtils.lerp(fr0.kneeFlexR, fr1.kneeFlexR, alpha),
      kneeFlexL: THREE.MathUtils.lerp(fr0.kneeFlexL, fr1.kneeFlexL, alpha),
      ankleDorsiR: THREE.MathUtils.lerp(fr0.ankleDorsiR, fr1.ankleDorsiR, alpha),
      ankleDorsiL: THREE.MathUtils.lerp(fr0.ankleDorsiL, fr1.ankleDorsiL, alpha),
      lumbarExt: THREE.MathUtils.lerp(fr0.lumbarExt, fr1.lumbarExt, alpha),
      armFlexR: THREE.MathUtils.lerp(fr0.armFlexR, fr1.armFlexR, alpha),
      armFlexL: THREE.MathUtils.lerp(fr0.armFlexL, fr1.armFlexL, alpha),
      elbowFlexR: THREE.MathUtils.lerp(fr0.elbowFlexR, fr1.elbowFlexR, alpha),
      elbowFlexL: THREE.MathUtils.lerp(fr0.elbowFlexL, fr1.elbowFlexL, alpha),
      proSupR: THREE.MathUtils.lerp(fr0.proSupR, fr1.proSupR, alpha),
    };
  }

  private computeEffectiveFaults(
    clip: OpenSimClip | null,
    coords: OpenSimFrameCoords | null
  ): EffectiveFaultAngles {
    const meta = clip ? inferClipMeta(clip) : { category: '下肢' as ExerciseCategory, exerciseType: 'squat' };
    const exType = meta.exerciseType;

    // Detect prone posture from exerciseType, with strict horizontal + low-pelvis geometric fallback
    let isProne = exType === 'pushup' || exType === 'plank';
    let armElevDeg = 0;
    if (this.osimPivots.torso) {
      const torsoQ = new THREE.Quaternion();
      this.osimPivots.torso.getWorldQuaternion(torsoQ);
      const torsoUp = new THREE.Vector3(0, 1, 0).applyQuaternion(torsoQ);
      if (!isProne && this.osimPivots.pelvis && this.osimPivots.talus_r) {
        const pelW = new THREE.Vector3();
        const ankW = new THREE.Vector3();
        this.osimPivots.pelvis.getWorldPosition(pelW);
        this.osimPivots.talus_r.getWorldPosition(ankW);
        if (pelW.y < 0.45 && Math.abs(pelW.y - ankW.y) < 0.25 && torsoUp.y < 0.45) {
          isProne = true;
        }
      }
      if (this.osimPivots.humerus_r && this.osimPivots.ulna_r && this.osimPivots.humerus_l && this.osimPivots.ulna_l) {
        const sR = new THREE.Vector3();
        const eR = new THREE.Vector3();
        const sL = new THREE.Vector3();
        const eL = new THREE.Vector3();
        this.osimPivots.humerus_r.getWorldPosition(sR);
        this.osimPivots.ulna_r.getWorldPosition(eR);
        this.osimPivots.humerus_l.getWorldPosition(sL);
        this.osimPivots.ulna_l.getWorldPosition(eL);
        const dirR = eR.sub(sR).normalize();
        const dirL = eL.sub(sL).normalize();
        const down = torsoUp.clone().negate();
        const elevR = THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(dirR.dot(down), -1, 1)));
        const elevL = THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(dirL.dot(down), -1, 1)));
        armElevDeg = Math.max(elevR, elevL);
      }
    }

    if (!this.faults.dynamicCoupling || !coords) {
      return {
        depthFactor: 1,
        kneeValgusDeg: isProne ? 0 : this.faults.kneeValgusDeg,
        lumbarFlexDeg: this.faults.lumbarFlexDeg,
        heelLiftDeg: isProne ? 0 : this.faults.heelLiftDeg,
        trunkLeanDeg: isProne ? 0 : this.faults.trunkLeanDeg,
        hipShiftDeg: this.faults.hipShiftDeg,
        elbowFlareDeg: this.faults.elbowFlareDeg,
        shoulderShrugDeg: this.faults.shoulderShrugDeg,
        isProne,
      };
    }

    const kneeFlexMax = Math.max(coords.kneeFlexR, coords.kneeFlexL);
    const hipFlexMax = Math.max(coords.hipFlexR, coords.hipFlexL);
    const ankleDorsiMax = Math.max(coords.ankleDorsiR, coords.ankleDorsiL);
    const armFlexMax = Math.max(Math.abs(coords.armFlexR), Math.abs(coords.armFlexL), armElevDeg);
    const elbowFlexMax = Math.max(coords.elbowFlexR, coords.elbowFlexL);

    if (isProne) {
      const dPushup = smoothstep(15, 75, elbowFlexMax);
      return {
        depthFactor: dPushup,
        kneeValgusDeg: 0,
        lumbarFlexDeg: this.faults.lumbarFlexDeg,
        heelLiftDeg: 0,
        trunkLeanDeg: 0,
        hipShiftDeg: this.faults.hipShiftDeg,
        elbowFlareDeg: this.faults.elbowFlareDeg,
        shoulderShrugDeg: this.faults.shoulderShrugDeg,
        isProne: true,
      };
    }

    const dFlex = smoothstep(15, 75, Math.max(kneeFlexMax, hipFlexMax));
    const dDeep = Math.max(
      smoothstep(50, 85, kneeFlexMax),
      exType === 'hinge' || exType === 'deadlift' ? smoothstep(45, 80, hipFlexMax) : 0
    );
    const dAnkle = smoothstep(12, 34, ankleDorsiMax);
    const dArm = smoothstep(20, 90, armFlexMax);

    return {
      depthFactor: Math.max(dFlex, dArm),
      kneeValgusDeg: this.faults.kneeValgusDeg * dFlex,
      lumbarFlexDeg:
        this.faults.lumbarFlexDeg > 0 ? this.faults.lumbarFlexDeg * dDeep : this.faults.lumbarFlexDeg * dFlex,
      heelLiftDeg: this.faults.heelLiftDeg * dAnkle,
      trunkLeanDeg: this.faults.trunkLeanDeg * dFlex,
      hipShiftDeg: this.faults.hipShiftDeg * dFlex,
      elbowFlareDeg: this.faults.elbowFlareDeg * dArm,
      shoulderShrugDeg: this.faults.shoulderShrugDeg * dArm,
      isProne: false,
    };
  }

  private sampleClipIndices(frameCount: number, normTime: number): { f0: number; f1: number; alpha: number } {
    if (frameCount <= 1) return { f0: 0, f1: 0, alpha: 0 };
    const exact = THREE.MathUtils.clamp(normTime, 0, 1) * (frameCount - 1);
    const f0 = Math.min(frameCount - 2, Math.floor(exact));
    const f1 = Math.min(frameCount - 1, f0 + 1);
    return { f0, f1, alpha: exact - f0 };
  }

  private sampleOpenSimCoords(clip: OpenSimClip | null, normTime: number): OpenSimFrameCoords | null {
    if (!clip || clip.frameCount === 0) return null;
    if (clip.frameCount === 1) return clip.frames[0]?.coords ?? null;
    const { f0, f1, alpha } = this.sampleClipIndices(clip.frameCount, normTime);
    const fr0 = clip.frames[f0];
    const fr1 = clip.frames[f1];
    if (!fr0 || !fr1) return null;
    return this.interpolateCoords(fr0.coords, fr1.coords, alpha);
  }

  private sampleMhrAngles(clip: MhrClipEntry | null, normTime: number) {
    if (!clip || clip.frameCount === 0) return null;
    const { f0, f1, alpha } = this.sampleClipIndices(clip.frameCount, normTime);
    const a0 = clip.angles[f0];
    const a1 = clip.angles[f1] ?? a0;
    if (!a0) return null;
    return {
      hipFlexR: THREE.MathUtils.lerp(a0.hipFlexR, a1.hipFlexR, alpha),
      hipFlexL: THREE.MathUtils.lerp(a0.hipFlexL, a1.hipFlexL, alpha),
      kneeFlexR: THREE.MathUtils.lerp(a0.kneeFlexR, a1.kneeFlexR, alpha),
      kneeFlexL: THREE.MathUtils.lerp(a0.kneeFlexL, a1.kneeFlexL, alpha),
      ankleDorsiR: THREE.MathUtils.lerp(a0.ankleDorsiR, a1.ankleDorsiR, alpha),
      ankleDorsiL: THREE.MathUtils.lerp(a0.ankleDorsiL, a1.ankleDorsiL, alpha),
      lumbarExt: THREE.MathUtils.lerp(a0.lumbarExt, a1.lumbarExt, alpha),
    };
  }

  public setFrame(normTime: number): CompareTelemetrySnapshot | null {
    this.normalizedTime = THREE.MathUtils.clamp(normTime, 0, 1);
    if (!this.ready) return null;

    const osimClip = this.getActiveOpenSimClip();
    const mhrClip = this.getActiveMhrClip();
    const faultOsimClip = this.activeFaultVariantId ? this.getOpenSimClipById(this.activeFaultVariantId) : null;
    const faultMhrClip = this.activeFaultVariantId ? this.getMhrClipById(this.activeFaultVariantId) : null;
    const blendOsim = faultOsimClip ? this.faultBlendAlpha : 0;
    const blendMhr = faultMhrClip ? this.faultBlendAlpha : 0;

    let fIdx = 0;
    let interpCoords: OpenSimFrameCoords | null = null;
    let effFaults: EffectiveFaultAngles | null = null;

    if (osimClip && osimClip.frameCount > 1) {
      fIdx = this.sampleClipIndices(osimClip.frameCount, this.normalizedTime).f0;
      const stdCoords = this.sampleOpenSimCoords(osimClip, this.normalizedTime);
      const fltCoords =
        faultOsimClip && blendOsim > 0.001 ? this.sampleOpenSimCoords(faultOsimClip, this.normalizedTime) : null;
      if (stdCoords && fltCoords) {
        interpCoords = this.interpolateCoords(stdCoords, fltCoords, blendOsim);
      } else {
        interpCoords = stdCoords;
      }
      effFaults = this.updateOpenSimPose(osimClip, faultOsimClip, this.normalizedTime, blendOsim, interpCoords);
    }

    let mhrAngles = null;
    if (mhrClip && mhrClip.frameCount > 1) {
      if (!effFaults) {
        effFaults = this.computeEffectiveFaults(osimClip, interpCoords);
      }
      const refOsim = blendOsim >= 0.5 && faultOsimClip ? faultOsimClip : osimClip;
      this.updateMhrPose(
        mhrClip,
        faultMhrClip,
        this.normalizedTime,
        blendMhr,
        effFaults,
        refOsim?.isWalking ?? false,
        Boolean(refOsim?.isAirborne)
      );
      const stdA = this.sampleMhrAngles(mhrClip, this.normalizedTime);
      const fltA = faultMhrClip && blendMhr > 0.001 ? this.sampleMhrAngles(faultMhrClip, this.normalizedTime) : null;
      if (stdA && fltA) {
        mhrAngles = {
          hipFlexR: THREE.MathUtils.lerp(stdA.hipFlexR, fltA.hipFlexR, blendMhr),
          hipFlexL: THREE.MathUtils.lerp(stdA.hipFlexL, fltA.hipFlexL, blendMhr),
          kneeFlexR: THREE.MathUtils.lerp(stdA.kneeFlexR, fltA.kneeFlexR, blendMhr),
          kneeFlexL: THREE.MathUtils.lerp(stdA.kneeFlexL, fltA.kneeFlexL, blendMhr),
          ankleDorsiR: THREE.MathUtils.lerp(stdA.ankleDorsiR, fltA.ankleDorsiR, blendMhr),
          ankleDorsiL: THREE.MathUtils.lerp(stdA.ankleDorsiL, fltA.ankleDorsiL, blendMhr),
          lumbarExt: THREE.MathUtils.lerp(stdA.lumbarExt, fltA.lumbarExt, blendMhr),
        };
      } else {
        mhrAngles = stdA;
      }
    }

    this.lastEffectiveFaults = effFaults;
    const shownOsim = blendOsim >= 0.5 && faultOsimClip ? faultOsimClip : osimClip;
    const shownMhr = blendMhr >= 0.5 && faultMhrClip ? faultMhrClip : mhrClip;

    return {
      clipId: this.activeClipId,
      frameIndex: fIdx,
      normalizedTime: this.normalizedTime,
      opensim: interpCoords,
      mhr: mhrAngles,
      opensimMetrics: shownOsim?.metrics ?? null,
      mhrMetrics: shownMhr?.metrics ?? null,
      effectiveFaults: effFaults,
    };
  }

  private updateOpenSimPose(
    stdClip: OpenSimClip,
    faultClip: OpenSimClip | null,
    normTime: number,
    blend: number,
    interpCoords: OpenSimFrameCoords | null
  ): EffectiveFaultAngles {
    const activeClip = blend >= 0.999 && faultClip ? faultClip : stdClip;
    const { f0, f1, alpha } = this.sampleClipIndices(stdClip.frameCount, normTime);
    const fr0 = stdClip.frames[f0];
    const fr1 = stdClip.frames[f1];
    if (!fr0 || !fr1) {
      return this.computeEffectiveFaults(activeClip, interpCoords);
    }

    const useFault = Boolean(faultClip && faultClip.frameCount > 1 && blend > 0.001);
    const fIdx = useFault && faultClip ? this.sampleClipIndices(faultClip.frameCount, normTime) : null;
    const ff0 = fIdx && faultClip ? faultClip.frames[fIdx.f0] : null;
    const ff1 = fIdx && faultClip ? faultClip.frames[fIdx.f1] : null;
    const fAlpha = fIdx ? fIdx.alpha : 0;

    for (const [bname, pivot] of Object.entries(this.osimPivots)) {
      if (useFault && blend >= 0.999 && ff0 && ff1) {
        const ft0 = ff0.locals[bname];
        const ft1 = ff1.locals[bname];
        if (!ft0 || !ft1) continue;
        this.tmpPosA.set(ft0.p[0], ft0.p[1], ft0.p[2]);
        this.tmpPosB.set(ft1.p[0], ft1.p[1], ft1.p[2]);
        pivot.position.lerpVectors(this.tmpPosA, this.tmpPosB, fAlpha);

        this.tmpQuatA.set(ft0.q[0], ft0.q[1], ft0.q[2], ft0.q[3]);
        this.tmpQuatB.set(ft1.q[0], ft1.q[1], ft1.q[2], ft1.q[3]);
        this.slerpShortest(this.tmpQuatA, this.tmpQuatB, fAlpha, pivot.quaternion);
        continue;
      }

      const t0 = fr0.locals[bname];
      const t1 = fr1.locals[bname];
      if (!t0 || !t1) continue;

      this.tmpPosA.set(t0.p[0], t0.p[1], t0.p[2]);
      this.tmpPosB.set(t1.p[0], t1.p[1], t1.p[2]);
      this.tmpPosC.lerpVectors(this.tmpPosA, this.tmpPosB, alpha);

      this.tmpQuatA.set(t0.q[0], t0.q[1], t0.q[2], t0.q[3]);
      this.tmpQuatB.set(t1.q[0], t1.q[1], t1.q[2], t1.q[3]);
      this.slerpShortest(this.tmpQuatA, this.tmpQuatB, alpha, this.tmpQuatC);

      if (useFault && ff0 && ff1) {
        const ft0 = ff0.locals[bname];
        const ft1 = ff1.locals[bname];
        if (ft0 && ft1) {
          this.tmpPosA.set(ft0.p[0], ft0.p[1], ft0.p[2]);
          this.tmpPosB.set(ft1.p[0], ft1.p[1], ft1.p[2]);
          this.tmpPosD.lerpVectors(this.tmpPosA, this.tmpPosB, fAlpha);
          pivot.position.lerpVectors(this.tmpPosC, this.tmpPosD, blend);

          this.tmpQuatA.set(ft0.q[0], ft0.q[1], ft0.q[2], ft0.q[3]);
          this.tmpQuatB.set(ft1.q[0], ft1.q[1], ft1.q[2], ft1.q[3]);
          this.slerpShortest(this.tmpQuatA, this.tmpQuatB, fAlpha, this.tmpQuatD);
          this.slerpShortest(this.tmpQuatC, this.tmpQuatD, blend, pivot.quaternion);
          continue;
        }
      }

      pivot.position.copy(this.tmpPosC);
      pivot.quaternion.copy(this.tmpQuatC);
    }

    this.osimGroup.updateMatrixWorld(true);
    const eff = this.computeEffectiveFaults(activeClip, interpCoords);

    this.applyClosedChainFaults({
      rootGroup: this.osimGroup,
      pelvisObj: this.osimPivots.pelvis,
      spineChain: [{ obj: this.osimPivots.torso, weight: 1.0 }],
      hipR: this.osimPivots.femur_r,
      kneeR: this.osimPivots.tibia_r,
      ankleR: this.osimPivots.talus_r,
      footR: this.osimPivots.calcn_r,
      ballR: this.osimPivots.toes_r,
      hipL: this.osimPivots.femur_l,
      kneeL: this.osimPivots.tibia_l,
      ankleL: this.osimPivots.talus_l,
      footL: this.osimPivots.calcn_l,
      ballL: this.osimPivots.toes_l,
      armR: this.osimPivots.humerus_r,
      forearmR: this.osimPivots.ulna_r,
      armL: this.osimPivots.humerus_l,
      forearmL: this.osimPivots.ulna_l,
      isWalking: activeClip.isWalking,
      isAirborne: Boolean(activeClip.isAirborne),
      eff,
    });

    // Update ground contact markers under left/right calcaneus
    if (this.showFootMarkers && this.osimPivots.calcn_r && this.osimPivots.calcn_l) {
      this.osimPivots.calcn_r.getWorldPosition(this.tmpVecA);
      this.osimGroup.worldToLocal(this.tmpVecA);
      this.calcnMarkerR.position.set(this.tmpVecA.x, 0.004, this.tmpVecA.z + 0.06);

      this.osimPivots.calcn_l.getWorldPosition(this.tmpVecB);
      this.osimGroup.worldToLocal(this.tmpVecB);
      this.calcnMarkerL.position.set(this.tmpVecB.x, 0.004, this.tmpVecB.z + 0.06);
    }

    return eff;
  }

  private getMhrTwistGroup(prefix: string, startIdx: number, endIdx: number): THREE.Object3D[] {
    const arr: THREE.Object3D[] = [];
    for (let i = startIdx; i <= endIdx; i++) {
      const b = this.mhrBoneByName[`${prefix}_twist${i}_proc`];
      if (b) arr.push(b);
    }
    return arr;
  }

  private updateMhrPose(
    stdClip: MhrClipEntry,
    faultClip: MhrClipEntry | null,
    normTime: number,
    blend: number,
    eff: EffectiveFaultAngles,
    isWalking: boolean,
    isAirborne: boolean
  ): void {
    if (!this.mhrMotionData || !this.mhrManifest) return;
    const data = this.mhrMotionData;
    const J = stdClip.jointCount;
    const stride = J * 8;

    const stdIdx = this.sampleClipIndices(stdClip.frameCount, normTime);
    const base0 = stdClip.byteOffset / 4 + stdIdx.f0 * stride;
    const base1 = stdClip.byteOffset / 4 + stdIdx.f1 * stride;
    const alpha = stdIdx.alpha;

    const useFault = Boolean(faultClip && faultClip.frameCount > 1 && faultClip.jointCount === J && blend > 0.001);
    const fltIdx = useFault && faultClip ? this.sampleClipIndices(faultClip.frameCount, normTime) : null;
    const fBase0 = fltIdx && faultClip ? faultClip.byteOffset / 4 + fltIdx.f0 * stride : 0;
    const fBase1 = fltIdx && faultClip ? faultClip.byteOffset / 4 + fltIdx.f1 * stride : 0;
    const fAlpha = fltIdx ? fltIdx.alpha : 0;

    for (let j = 0; j < J; j++) {
      const bone = this.mhrBones[j];

      if (useFault && blend >= 0.999) {
        const fo0 = fBase0 + j * 8;
        const fo1 = fBase1 + j * 8;
        this.tmpPosA.set(data[fo0], data[fo0 + 1], data[fo0 + 2]);
        this.tmpPosB.set(data[fo1], data[fo1 + 1], data[fo1 + 2]);
        bone.position.lerpVectors(this.tmpPosA, this.tmpPosB, fAlpha);

        this.tmpQuatA.set(data[fo0 + 3], data[fo0 + 4], data[fo0 + 5], data[fo0 + 6]);
        this.tmpQuatB.set(data[fo1 + 3], data[fo1 + 4], data[fo1 + 5], data[fo1 + 6]);
        this.slerpShortest(this.tmpQuatA, this.tmpQuatB, fAlpha, bone.quaternion);

        const s = THREE.MathUtils.lerp(data[fo0 + 7], data[fo1 + 7], fAlpha);
        bone.scale.setScalar(s);
        continue;
      }

      const o0 = base0 + j * 8;
      const o1 = base1 + j * 8;

      this.tmpPosA.set(data[o0], data[o0 + 1], data[o0 + 2]);
      this.tmpPosB.set(data[o1], data[o1 + 1], data[o1 + 2]);
      this.tmpPosC.lerpVectors(this.tmpPosA, this.tmpPosB, alpha);

      this.tmpQuatA.set(data[o0 + 3], data[o0 + 4], data[o0 + 5], data[o0 + 6]);
      this.tmpQuatB.set(data[o1 + 3], data[o1 + 4], data[o1 + 5], data[o1 + 6]);
      this.slerpShortest(this.tmpQuatA, this.tmpQuatB, alpha, this.tmpQuatC);

      const sStd = THREE.MathUtils.lerp(data[o0 + 7], data[o1 + 7], alpha);

      if (useFault) {
        const fo0 = fBase0 + j * 8;
        const fo1 = fBase1 + j * 8;
        this.tmpPosA.set(data[fo0], data[fo0 + 1], data[fo0 + 2]);
        this.tmpPosB.set(data[fo1], data[fo1 + 1], data[fo1 + 2]);
        this.tmpPosD.lerpVectors(this.tmpPosA, this.tmpPosB, fAlpha);
        bone.position.lerpVectors(this.tmpPosC, this.tmpPosD, blend);

        this.tmpQuatA.set(data[fo0 + 3], data[fo0 + 4], data[fo0 + 5], data[fo0 + 6]);
        this.tmpQuatB.set(data[fo1 + 3], data[fo1 + 4], data[fo1 + 5], data[fo1 + 6]);
        this.slerpShortest(this.tmpQuatA, this.tmpQuatB, fAlpha, this.tmpQuatD);
        this.slerpShortest(this.tmpQuatC, this.tmpQuatD, blend, bone.quaternion);

        const sFlt = THREE.MathUtils.lerp(data[fo0 + 7], data[fo1 + 7], fAlpha);
        bone.scale.setScalar(THREE.MathUtils.lerp(sStd, sFlt, blend));
      } else {
        bone.position.copy(this.tmpPosC);
        bone.quaternion.copy(this.tmpQuatC);
        bone.scale.setScalar(sStd);
      }
    }

    this.mhrGroup.updateMatrixWorld(true);

    const ki = this.mhrManifest.keyJointIndices;
    this.applyClosedChainFaults({
      rootGroup: this.mhrGroup,
      pelvisObj: this.mhrBones[ki.root],
      spineChain: [
        { obj: this.mhrBones[ki.c_spine0], weight: 0.25 },
        { obj: this.mhrBones[ki.c_spine1], weight: 0.35 },
        { obj: this.mhrBones[ki.c_spine2], weight: 0.25 },
        { obj: this.mhrBones[ki.c_spine3], weight: 0.15 },
      ],
      neckObj: this.mhrBones[ki.c_neck],
      hipR: this.mhrBones[ki.r_upleg],
      kneeR: this.mhrBones[ki.r_lowleg],
      ankleR: this.mhrBones[ki.r_foot],
      footR: this.mhrBones[ki.r_foot],
      ballR: this.mhrBones[ki.r_ball],
      hipL: this.mhrBones[ki.l_upleg],
      kneeL: this.mhrBones[ki.l_lowleg],
      ankleL: this.mhrBones[ki.l_foot],
      footL: this.mhrBones[ki.l_foot],
      ballL: this.mhrBones[ki.l_ball],
      clavicleR: this.mhrBoneByName.r_clavicle,
      armR: this.mhrBones[ki.r_uparm],
      forearmR: this.mhrBones[ki.r_lowarm],
      clavicleL: this.mhrBoneByName.l_clavicle,
      armL: this.mhrBones[ki.l_uparm],
      forearmL: this.mhrBones[ki.l_lowarm],
      uplegTwistR: this.getMhrTwistGroup('r_upleg', 0, 4),
      lowlegTwistR: this.getMhrTwistGroup('r_lowleg', 1, 4),
      uplegTwistL: this.getMhrTwistGroup('l_upleg', 0, 4),
      lowlegTwistL: this.getMhrTwistGroup('l_lowleg', 1, 4),
      uparmTwistR: this.getMhrTwistGroup('r_uparm', 0, 4),
      uparmTwistL: this.getMhrTwistGroup('l_uparm', 0, 4),
      isWalking,
      isAirborne,
      eff,
    });

    this.updateMhrSkeletonInstances();
  }

  private applyWorldDeltaQuat(obj: THREE.Object3D | undefined, deltaWorldQ: THREE.Quaternion): void {
    if (!obj) return;
    obj.parent?.updateWorldMatrix(true, false);
    const parentWorldQ = new THREE.Quaternion();
    obj.parent?.getWorldQuaternion(parentWorldQ);
    const invParent = parentWorldQ.clone().invert();
    const deltaParent = invParent.multiply(deltaWorldQ).multiply(parentWorldQ);
    obj.quaternion.premultiply(deltaParent).normalize();
  }

  private applyWorldAxisFault(obj: THREE.Object3D | undefined, worldAxis: THREE.Vector3, deg: number): void {
    if (!obj || Math.abs(deg) < 1e-4) return;
    const deltaWorldQ = new THREE.Quaternion().setFromAxisAngle(
      worldAxis.clone().normalize(),
      THREE.MathUtils.degToRad(deg)
    );
    this.applyWorldDeltaQuat(obj, deltaWorldQ);
  }

  private slerpShortest(
    qA: THREE.Quaternion,
    qB: THREE.Quaternion,
    alpha: number,
    out: THREE.Quaternion
  ): void {
    qA.normalize();
    qB.normalize();
    if (qA.dot(qB) < 0) {
      qB.set(-qB.x, -qB.y, -qB.z, -qB.w);
    }
    out.slerpQuaternions(qA, qB, alpha).normalize();
  }

  private extractLocalXTwistRad(qDeltaLocal: THREE.Quaternion): number {
    const q = this.tmpQuatC.copy(qDeltaLocal).normalize();
    if (q.w < 0) {
      q.set(-q.x, -q.y, -q.z, -q.w);
    }
    const lenSq = q.x * q.x + q.w * q.w;
    if (lenSq < 1e-4) return 0;
    const invLen = 1 / Math.sqrt(lenSq);
    const qx = q.x * invLen;
    const qw = q.w * invLen;
    let angle = 2 * Math.atan2(qx, qw);
    if (angle > Math.PI) angle -= 2 * Math.PI;
    if (angle < -Math.PI) angle += 2 * Math.PI;
    return THREE.MathUtils.clamp(angle, -Math.PI * 0.5, Math.PI * 0.5);
  }

  private applyProximalTwistProcs(
    origLocalQ: THREE.Quaternion,
    newLocalQ: THREE.Quaternion,
    twistProcs: THREE.Object3D[] | undefined
  ): void {
    if (!twistProcs || twistProcs.length === 0) return;
    const deltaLocal = origLocalQ.clone().invert().multiply(newLocalQ);
    const twistRad = this.extractLocalXTwistRad(deltaLocal);
    if (Math.abs(twistRad) < 1e-4) return;
    const weights = [1.0, 0.75, 0.5, 0.25, 0.0];
    const xAxis = new THREE.Vector3(1, 0, 0);
    for (let i = 0; i < twistProcs.length && i < weights.length; i++) {
      const w = weights[i];
      if (w === 0) continue;
      const qCounter = new THREE.Quaternion().setFromAxisAngle(xAxis, -w * twistRad);
      twistProcs[i].quaternion.multiply(qCounter).normalize();
    }
  }

  private applyDistalTwistProcs(
    kneeDeltaRad: number,
    ankleDeltaRad: number,
    lowlegProcs: THREE.Object3D[] | undefined
  ): void {
    if (!lowlegProcs || lowlegProcs.length === 0) return;
    if (Math.abs(kneeDeltaRad) < 1e-4 && Math.abs(ankleDeltaRad) < 1e-4) return;
    const weights = [0.25, 0.5, 0.75, 1.0];
    const xAxis = new THREE.Vector3(1, 0, 0);
    for (let i = 0; i < lowlegProcs.length && i < weights.length; i++) {
      const w = weights[i];
      const ang = -(1 - w) * kneeDeltaRad + w * ankleDeltaRad;
      if (Math.abs(ang) < 1e-4) continue;
      const qCorr = new THREE.Quaternion().setFromAxisAngle(xAxis, ang);
      lowlegProcs[i].quaternion.multiply(qCorr).normalize();
    }
  }

  private solveLegIK(
    hipObj: THREE.Object3D,
    kneeObj: THREE.Object3D,
    ankleObj: THREE.Object3D,
    footObj: THREE.Object3D,
    targetAnkleWorld: THREE.Vector3,
    kneePoleWorld: THREE.Vector3,
    targetFootWorldQuat: THREE.Quaternion,
    femoralInternalRotDeg: number,
    uplegTwistProcs?: THREE.Object3D[],
    lowlegTwistProcs?: THREE.Object3D[]
  ): void {
    const hipW = new THREE.Vector3();
    const kneeW = new THREE.Vector3();
    const ankleW = new THREE.Vector3();
    hipObj.getWorldPosition(hipW);
    kneeObj.getWorldPosition(kneeW);
    ankleObj.getWorldPosition(ankleW);

    const L1 = hipW.distanceTo(kneeW);
    const L2 = kneeW.distanceTo(ankleW);
    if (L1 < 1e-4 || L2 < 1e-4) return;

    const origHipLocalQ = hipObj.quaternion.clone();
    const origKneeLocalQ = kneeObj.quaternion.clone();
    const origAnkleLocalQ = ankleObj.quaternion.clone();

    const toTarget = new THREE.Vector3().subVectors(targetAnkleWorld, hipW);
    const maxReach = (L1 + L2) * 0.994;
    const minReach = Math.abs(L1 - L2) + 0.02;
    const dist = THREE.MathUtils.clamp(toTarget.length(), minReach, maxReach);
    const dir = toTarget.clone().normalize();

    // Clamp effective ankle target inside maxReach so shank aim matches law-of-cosines
    const effectiveAnkle = hipW.clone().addScaledVector(dir, dist);

    // Project pole orthogonal to hip->ankle axis
    const bendAxis = kneePoleWorld.clone().addScaledVector(dir, -kneePoleWorld.dot(dir));
    if (bendAxis.lengthSq() < 1e-6) {
      bendAxis.set(0, 0, 1).addScaledVector(dir, -dir.z);
    }
    bendAxis.normalize();

    // Law of cosines for exact knee placement
    const cosA = THREE.MathUtils.clamp((L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist), -1, 1);
    const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
    const targetKneePos = hipW
      .clone()
      .addScaledVector(dir, L1 * cosA)
      .addScaledVector(bendAxis, L1 * sinA);

    // Aim hip -> knee
    const curThighDir = new THREE.Vector3().subVectors(kneeW, hipW).normalize();
    const newThighDir = new THREE.Vector3().subVectors(targetKneePos, hipW).normalize();
    const swingHip = new THREE.Quaternion().setFromUnitVectors(curThighDir, newThighDir);
    this.applyWorldDeltaQuat(hipObj, swingHip);

    // True femoral internal/external rotation around thigh axis so patella & knee track valgus
    if (Math.abs(femoralInternalRotDeg) > 0.01) {
      this.applyWorldAxisFault(hipObj, newThighDir, femoralInternalRotDeg);
    }

    // Counter-twist MHR upleg procedural twist bones to eliminate proximal groin/thigh pinching
    this.applyProximalTwistProcs(origHipLocalQ, hipObj.quaternion, uplegTwistProcs);

    hipObj.updateWorldMatrix(true, true);
    const curKneePos = new THREE.Vector3();
    const curAnklePos = new THREE.Vector3();
    kneeObj.getWorldPosition(curKneePos);
    ankleObj.getWorldPosition(curAnklePos);

    const curShankDir = new THREE.Vector3().subVectors(curAnklePos, curKneePos).normalize();
    const newShankDir = new THREE.Vector3().subVectors(effectiveAnkle, curKneePos).normalize();
    const swingKnee = new THREE.Quaternion().setFromUnitVectors(curShankDir, newShankDir);
    this.applyWorldDeltaQuat(kneeObj, swingKnee);

    // Re-lock foot orientation onto floor / target heel-lift pitch
    ankleObj.updateWorldMatrix(true, true);
    const curFootQ = new THREE.Quaternion();
    footObj.getWorldQuaternion(curFootQ);
    const footDelta = targetFootWorldQuat.clone().multiply(curFootQ.invert());
    this.applyWorldDeltaQuat(ankleObj, footDelta);

    // Smoothly distribute knee/ankle axial twist across MHR lowleg twist bones
    if (lowlegTwistProcs && lowlegTwistProcs.length > 0) {
      const kneeTwistRad = this.extractLocalXTwistRad(origKneeLocalQ.clone().invert().multiply(kneeObj.quaternion));
      const ankleTwistRad = this.extractLocalXTwistRad(origAnkleLocalQ.clone().invert().multiply(ankleObj.quaternion));
      this.applyDistalTwistProcs(kneeTwistRad, ankleTwistRad, lowlegTwistProcs);
    }
  }

  private translateObjWorld(obj: THREE.Object3D, worldDelta: THREE.Vector3): void {
    obj.parent?.updateWorldMatrix(true, false);
    const invParentQ = new THREE.Quaternion();
    obj.parent?.getWorldQuaternion(invParentQ);
    invParentQ.invert();
    obj.position.add(worldDelta.clone().applyQuaternion(invParentQ));
  }

  private applyClosedChainFaults(cfg: {
    rootGroup: THREE.Group;
    pelvisObj: THREE.Object3D | undefined;
    spineChain: { obj: THREE.Object3D | undefined; weight: number }[];
    neckObj?: THREE.Object3D | undefined;
    hipR: THREE.Object3D | undefined;
    kneeR: THREE.Object3D | undefined;
    ankleR: THREE.Object3D | undefined;
    footR: THREE.Object3D | undefined;
    ballR: THREE.Object3D | undefined;
    hipL: THREE.Object3D | undefined;
    kneeL: THREE.Object3D | undefined;
    ankleL: THREE.Object3D | undefined;
    footL: THREE.Object3D | undefined;
    ballL: THREE.Object3D | undefined;
    clavicleR?: THREE.Object3D | undefined;
    armR?: THREE.Object3D | undefined;
    forearmR?: THREE.Object3D | undefined;
    clavicleL?: THREE.Object3D | undefined;
    armL?: THREE.Object3D | undefined;
    forearmL?: THREE.Object3D | undefined;
    uplegTwistR?: THREE.Object3D[];
    lowlegTwistR?: THREE.Object3D[];
    uplegTwistL?: THREE.Object3D[];
    lowlegTwistL?: THREE.Object3D[];
    uparmTwistR?: THREE.Object3D[];
    uparmTwistL?: THREE.Object3D[];
    isWalking: boolean;
    isAirborne: boolean;
    eff: EffectiveFaultAngles;
  }): void {
    const {
      rootGroup,
      pelvisObj,
      spineChain,
      neckObj,
      hipR,
      kneeR,
      ankleR,
      footR,
      ballR,
      hipL,
      kneeL,
      ankleL,
      footL,
      ballL,
      clavicleR,
      armR,
      forearmR,
      clavicleL,
      armL,
      forearmL,
      uplegTwistR,
      lowlegTwistR,
      uplegTwistL,
      lowlegTwistL,
      uparmTwistR,
      uparmTwistL,
      isWalking,
      isAirborne,
      eff,
    } = cfg;
    if (!pelvisObj || !hipR || !kneeR || !ankleR || !footR || !ballR || !hipL || !kneeL || !ankleL || !footL || !ballL) {
      return;
    }

    const hasAnyFault =
      Math.abs(eff.kneeValgusDeg) > 0.01 ||
      Math.abs(eff.lumbarFlexDeg) > 0.01 ||
      Math.abs(eff.heelLiftDeg) > 0.01 ||
      Math.abs(eff.trunkLeanDeg) > 0.01 ||
      Math.abs(eff.hipShiftDeg) > 0.01 ||
      Math.abs(eff.elbowFlareDeg) > 0.01 ||
      Math.abs(eff.shoulderShrugDeg) > 0.01;
    if (!hasAnyFault) return;

    const worldUp = new THREE.Vector3(0, 1, 0);
    const hipRW0 = new THREE.Vector3();
    const hipLW0 = new THREE.Vector3();
    hipR.getWorldPosition(hipRW0);
    hipL.getWorldPosition(hipLW0);
    const origHipMid = new THREE.Vector3().addVectors(hipRW0, hipLW0).multiplyScalar(0.5);

    // Character-aligned anatomical axes computed geometrically from joint positions
    // (avoids bind-pose local axis discrepancies between OpenSim torso and MHR c_spine3)
    const bodyLeft = new THREE.Vector3().subVectors(hipLW0, hipRW0);
    if (bodyLeft.lengthSq() < 1e-6) bodyLeft.set(1, 0, 0);
    bodyLeft.normalize();

    const torsoObj = spineChain[spineChain.length - 1]?.obj ?? pelvisObj;
    const torsoW0 = new THREE.Vector3();
    torsoObj.getWorldPosition(torsoW0);
    const bodyUp = new THREE.Vector3().subVectors(torsoW0, origHipMid);
    if (bodyUp.lengthSq() < 1e-5) {
      bodyUp.set(0, 1, 0);
    } else {
      bodyUp.normalize();
    }

    const bodyForward = new THREE.Vector3().crossVectors(bodyLeft, bodyUp);
    if (bodyForward.lengthSq() < 1e-6) bodyForward.set(0, 0, 1);
    bodyForward.normalize();

    const sagittalForward = new THREE.Vector3(bodyForward.x, 0, bodyForward.z);
    if (sagittalForward.lengthSq() < 1e-6) sagittalForward.set(0, 0, 1);
    sagittalForward.normalize();

    // 1. Capture original clean world anchors prior to any fault edits
    const captureLeg = (
      hip: THREE.Object3D,
      knee: THREE.Object3D,
      ankle: THREE.Object3D,
      foot: THREE.Object3D,
      ball: THREE.Object3D
    ) => {
      const hW = new THREE.Vector3();
      const kW = new THREE.Vector3();
      const aW = new THREE.Vector3();
      const bW = new THREE.Vector3();
      const fQ = new THREE.Quaternion();
      hip.getWorldPosition(hW);
      knee.getWorldPosition(kW);
      ankle.getWorldPosition(aW);
      ball.getWorldPosition(bW);
      foot.getWorldQuaternion(fQ);

      const L1 = hW.distanceTo(kW);
      const L2 = kW.distanceTo(aW);
      const legAxis = new THREE.Vector3().subVectors(aW, hW).normalize();
      const kneeVec = new THREE.Vector3().subVectors(kW, hW);
      const pole = kneeVec.addScaledVector(legAxis, -kneeVec.dot(legAxis));
      if (pole.dot(sagittalForward) < 0) {
        pole.addScaledVector(sagittalForward, Math.abs(pole.dot(sagittalForward)) + 0.12);
      } else {
        pole.addScaledVector(sagittalForward, 0.08);
      }
      if (pole.lengthSq() < 1e-6) pole.copy(sagittalForward);
      pole.normalize();

      // Continuous C1 stance weight with zero step discontinuities
      const stanceWeight =
        isWalking || isAirborne
          ? 1 - smoothstep(0.045, 0.11, bW.y)
          : 1 - smoothstep(0.06, 0.14, bW.y);
      return { hW, aW, bW, fQ, pole, L1, L2, stanceWeight };
    };

    const legR = captureLeg(hipR, kneeR, ankleR, footR, ballR);
    const legL = captureLeg(hipL, kneeL, ankleL, footL, ballL);

    // 2. Lumbar flexion / Butt-Wink (with posterior pelvic tilt) OR prone Hip Sag
    if (Math.abs(eff.lumbarFlexDeg) > 0.01) {
      if (eff.isProne) {
        // Negative = hip sag / lumbar hyperextension in pushup/plank; Positive = pike/rounding
        this.applyWorldAxisFault(pelvisObj, bodyLeft, -0.85 * eff.lumbarFlexDeg);
        // Counter-rotate hips so toes remain grounded near the floor instead of lifting/penetrating
        this.applyWorldAxisFault(hipR, bodyLeft, 0.65 * eff.lumbarFlexDeg);
        this.applyWorldAxisFault(hipL, bodyLeft, 0.65 * eff.lumbarFlexDeg);
        for (const seg of spineChain) {
          this.applyWorldAxisFault(seg.obj, bodyLeft, 1.45 * eff.lumbarFlexDeg * seg.weight);
        }
        if (neckObj) {
          this.applyWorldAxisFault(neckObj, bodyLeft, -0.35 * eff.lumbarFlexDeg);
        }
        const sagY =
          eff.lumbarFlexDeg < 0
            ? -Math.min(0.085, 0.004 * Math.abs(eff.lumbarFlexDeg))
            : Math.min(0.06, 0.0025 * eff.lumbarFlexDeg);
        const pelvisW = new THREE.Vector3();
        pelvisObj.getWorldPosition(pelvisW);
        const clampedSag = Math.max(0.08 - pelvisW.y, sagY);
        this.translateObjWorld(pelvisObj, new THREE.Vector3(0, clampedSag, 0));
      } else if (eff.lumbarFlexDeg > 0) {
        // True Butt-Wink: posterior pelvic tilt (-bodyLeft) + compensatory lumbar rounding (+bodyLeft)
        const postTilt = -0.42 * eff.lumbarFlexDeg;
        this.applyWorldAxisFault(pelvisObj, bodyLeft, postTilt);
        for (const seg of spineChain) {
          this.applyWorldAxisFault(seg.obj, bodyLeft, 1.27 * eff.lumbarFlexDeg * seg.weight);
        }
        if (neckObj) {
          this.applyWorldAxisFault(neckObj, bodyLeft, -0.35 * eff.lumbarFlexDeg);
        }
      } else {
        // Upright lumbar hyperextension (e.g. leaning back during press)
        this.applyWorldAxisFault(pelvisObj, bodyLeft, -0.25 * eff.lumbarFlexDeg);
        for (const seg of spineChain) {
          this.applyWorldAxisFault(seg.obj, bodyLeft, 1.15 * eff.lumbarFlexDeg * seg.weight);
        }
        if (neckObj) {
          this.applyWorldAxisFault(neckObj, bodyLeft, -0.3 * eff.lumbarFlexDeg);
        }
      }
    }

    // 3. Hip-hinge trunk lean & asymmetric lateral hip shift
    if (!eff.isProne) {
      if (Math.abs(eff.trunkLeanDeg) > 0.01) {
        this.applyWorldAxisFault(pelvisObj, bodyLeft, eff.trunkLeanDeg);
      }
      if (Math.abs(eff.hipShiftDeg) > 0.01) {
        this.applyWorldAxisFault(pelvisObj, bodyForward, 0.55 * eff.hipShiftDeg);
      }

      if (
        Math.abs(eff.trunkLeanDeg) > 0.01 ||
        Math.abs(eff.hipShiftDeg) > 0.01 ||
        Math.abs(eff.lumbarFlexDeg) > 0.01
      ) {
        rootGroup.updateMatrixWorld(true);
        const curHR = new THREE.Vector3();
        const curHL = new THREE.Vector3();
        hipR.getWorldPosition(curHR);
        hipL.getWorldPosition(curHL);
        const curHipMid = curHR.add(curHL).multiplyScalar(0.5);
        const worldShift = new THREE.Vector3()
          .subVectors(origHipMid, curHipMid)
          .addScaledVector(sagittalForward, -0.0012 * eff.trunkLeanDeg)
          .addScaledVector(bodyLeft, -0.004 * eff.hipShiftDeg);
        this.translateObjWorld(pelvisObj, worldShift);
      }
    } else if (Math.abs(eff.hipShiftDeg) > 0.01) {
      this.applyWorldAxisFault(pelvisObj, bodyForward, 0.45 * eff.hipShiftDeg);
      this.translateObjWorld(pelvisObj, bodyLeft.clone().multiplyScalar(-0.0025 * eff.hipShiftDeg));
    }

    rootGroup.updateMatrixWorld(true);

    // 4. Upright Closed-Chain 2-Bone Leg IK (valgus + femoral IR, ball-of-foot heel lift, reach-safe pelvis height)
    if (!eff.isProne) {
      const needLegIK =
        Math.abs(eff.kneeValgusDeg) > 0.01 ||
        Math.abs(eff.heelLiftDeg) > 0.01 ||
        Math.abs(eff.trunkLeanDeg) > 0.01 ||
        Math.abs(eff.hipShiftDeg) > 0.01 ||
        Math.abs(eff.lumbarFlexDeg) > 0.01;

      if (needLegIK) {
        const computeAnkleTarget = (orig: ReturnType<typeof captureLeg>) => {
          const heelDeg = eff.heelLiftDeg * orig.stanceWeight;
          const qHeel = new THREE.Quaternion().setFromAxisAngle(bodyLeft, THREE.MathUtils.degToRad(heelDeg));
          const targetAnkle = orig.aW.clone().sub(orig.bW).applyQuaternion(qHeel).add(orig.bW);
          const targetFootQuat = qHeel.clone().multiply(orig.fQ);
          return { heelDeg, targetAnkle, targetFootQuat };
        };

        const tgtR = computeAnkleTarget(legR);
        const tgtL = computeAnkleTarget(legL);

        // Raise pelvis gently with heel lift so COM elevates instead of forcing knee buckle at shallow depth
        if (eff.heelLiftDeg > 0.01) {
          let liftSum = 0;
          let liftWeight = 0;
          if (legR.stanceWeight > 0.25) {
            liftSum += Math.max(0, tgtR.targetAnkle.y - legR.aW.y) * legR.stanceWeight;
            liftWeight += legR.stanceWeight;
          }
          if (legL.stanceWeight > 0.25) {
            liftSum += Math.max(0, tgtL.targetAnkle.y - legL.aW.y) * legL.stanceWeight;
            liftWeight += legL.stanceWeight;
          }
          if (liftWeight > 0) {
            const avgLiftY = liftSum / liftWeight;
            this.translateObjWorld(pelvisObj, new THREE.Vector3(0, 0.52 * avgLiftY, 0));
            rootGroup.updateMatrixWorld(true);
          }
        }

        // Reach-safe pelvis drop: if trunk lean / hip shift / heel lift pushes a stance leg past maxReach, drop pelvis slightly
        const curHipR = new THREE.Vector3();
        const curHipL = new THREE.Vector3();
        hipR.getWorldPosition(curHipR);
        hipL.getWorldPosition(curHipL);
        let maxExcess = 0;
        if (legR.stanceWeight > 0.25) {
          const dR = curHipR.distanceTo(tgtR.targetAnkle);
          maxExcess = Math.max(maxExcess, dR - (legR.L1 + legR.L2) * 0.992);
        }
        if (legL.stanceWeight > 0.25) {
          const dL = curHipL.distanceTo(tgtL.targetAnkle);
          maxExcess = Math.max(maxExcess, dL - (legL.L1 + legL.L2) * 0.992);
        }
        if (maxExcess > 0) {
          const dropY = Math.min(0.10, maxExcess + 0.004);
          this.translateObjWorld(pelvisObj, new THREE.Vector3(0, -dropY, 0));
          rootGroup.updateMatrixWorld(true);
        }

        const solveSide = (
          hip: THREE.Object3D,
          knee: THREE.Object3D,
          ankle: THREE.Object3D,
          foot: THREE.Object3D,
          ball: THREE.Object3D,
          orig: ReturnType<typeof captureLeg>,
          tgt: { heelDeg: number; targetAnkle: THREE.Vector3; targetFootQuat: THREE.Quaternion },
          valgusSign: number,
          uplegProcs?: THREE.Object3D[],
          lowlegProcs?: THREE.Object3D[]
        ) => {
          const valgusDeg = eff.kneeValgusDeg * orig.stanceWeight;
          const curHipW = new THREE.Vector3();
          hip.getWorldPosition(curHipW);
          const legAxis = new THREE.Vector3().subVectors(tgt.targetAnkle, curHipW).normalize();
          const qValgus = new THREE.Quaternion().setFromAxisAngle(
            legAxis,
            THREE.MathUtils.degToRad(valgusSign * valgusDeg)
          );
          const targetPole = orig.pole.clone().applyQuaternion(qValgus);

          // True femoral internal rotation tracks patella/kneecap medially into valgus
          const femoralIRDeg = valgusSign * 0.72 * valgusDeg;

          this.solveLegIK(
            hip,
            knee,
            ankle,
            foot,
            tgt.targetAnkle,
            targetPole,
            tgt.targetFootQuat,
            femoralIRDeg,
            uplegProcs,
            lowlegProcs
          );

          // Counter-rotate toes/forefoot so toes rest flat on floor when heel lifts
          if (Math.abs(tgt.heelDeg) > 0.01) {
            this.applyWorldAxisFault(ball, bodyLeft, -tgt.heelDeg);
          }
        };

        solveSide(hipR, kneeR, ankleR, footR, ballR, legR, tgtR, -1, uplegTwistR, lowlegTwistR);
        solveSide(hipL, kneeL, ankleL, footL, ballL, legL, tgtL, +1, uplegTwistL, lowlegTwistL);
        rootGroup.updateMatrixWorld(true);
      }
    }

    // 5. Upper-Body Faults: Shoulder Shrug & Elbow Flare (both OpenSim & Meta MHR)
    if (Math.abs(eff.shoulderShrugDeg) > 0.01 && armR && armL) {
      if (clavicleR && clavicleL) {
        // MHR has dedicated clavicles
        this.applyWorldAxisFault(clavicleR, bodyForward, -0.9 * eff.shoulderShrugDeg);
        this.applyWorldAxisFault(clavicleL, bodyForward, 0.9 * eff.shoulderShrugDeg);
        this.translateObjWorld(clavicleR, bodyUp.clone().multiplyScalar(0.0012 * eff.shoulderShrugDeg));
        this.translateObjWorld(clavicleL, bodyUp.clone().multiplyScalar(0.0012 * eff.shoulderShrugDeg));
        this.applyWorldAxisFault(armR, bodyForward, 0.35 * eff.shoulderShrugDeg);
        this.applyWorldAxisFault(armL, bodyForward, -0.35 * eff.shoulderShrugDeg);
      } else {
        // OpenSim attaches humerus directly to torso
        this.translateObjWorld(armR, bodyUp.clone().multiplyScalar(0.0032 * eff.shoulderShrugDeg));
        this.translateObjWorld(armL, bodyUp.clone().multiplyScalar(0.0032 * eff.shoulderShrugDeg));
        this.applyWorldAxisFault(armR, bodyForward, -0.28 * eff.shoulderShrugDeg);
        this.applyWorldAxisFault(armL, bodyForward, 0.28 * eff.shoulderShrugDeg);
        if (spineChain[0]?.obj) {
          this.applyWorldAxisFault(spineChain[0].obj, bodyLeft, -0.12 * eff.shoulderShrugDeg);
        }
      }
      rootGroup.updateMatrixWorld(true);
    }

    if (Math.abs(eff.elbowFlareDeg) > 0.01 && armR && armL) {
      const flareArm = (
        arm: THREE.Object3D,
        forearm: THREE.Object3D | undefined,
        uprightSign: number,
        twistProcs?: THREE.Object3D[]
      ) => {
        if (!forearm) return;
        const origArmLocalQ = arm.quaternion.clone();

        if (eff.isProne) {
          // In prone pushup (head +Z, left +X), rotate around worldUp (0,1,0) so elbows flare forward/outward toward T-pose
          const proneYawSign = -uprightSign; // +1 for Right arm, -1 for Left arm
          this.applyWorldAxisFault(arm, worldUp, proneYawSign * eff.elbowFlareDeg);
          this.applyWorldAxisFault(arm, bodyUp, uprightSign * 0.25 * eff.elbowFlareDeg);
          this.applyProximalTwistProcs(origArmLocalQ, arm.quaternion, twistProcs);
          this.applyWorldAxisFault(forearm, worldUp, -proneYawSign * 0.55 * eff.elbowFlareDeg);
        } else {
          const sW = new THREE.Vector3();
          const eW = new THREE.Vector3();
          arm.getWorldPosition(sW);
          forearm.getWorldPosition(eW);
          const armDir = new THREE.Vector3().subVectors(eW, sW);
          if (armDir.lengthSq() < 1e-6) return;
          armDir.normalize();

          const flareAxis = new THREE.Vector3().crossVectors(armDir, bodyLeft);
          if (flareAxis.lengthSq() < 0.05) {
            flareAxis.copy(bodyUp);
          } else {
            flareAxis.normalize();
          }

          this.applyWorldAxisFault(arm, flareAxis, uprightSign * eff.elbowFlareDeg);
          this.applyProximalTwistProcs(origArmLocalQ, arm.quaternion, twistProcs);
        }
      };

      flareArm(armR, forearmR, -1, uparmTwistR);
      flareArm(armL, forearmL, +1, uparmTwistL);
      rootGroup.updateMatrixWorld(true);
    }

    void worldUp;
  }

  private updateMhrSkeletonInstances(): void {
    if (!this.mhrJointInstances || !this.mhrBoneInstances || !this.mhrManifest) return;
    this.tmpInvRoot.copy(this.mhrGroup.matrixWorld).invert();

    const names = this.mhrManifest.jointNames;
    for (let idx = 0; idx < this.mhrBodyIndices.length; idx++) {
      const ji = this.mhrBodyIndices[idx];
      const bone = this.mhrBones[ji];
      this.tmpVecA.setFromMatrixPosition(bone.matrixWorld).applyMatrix4(this.tmpInvRoot);
      const isFinger = /thumb|index|middle|ring|pinky/.test(names[ji]);
      const rad = isFinger ? 0.52 : ji === 1 || ji === 113 ? 1.35 : 1.0;
      this.tmpScale.setScalar(rad);
      this.tmpMat4.compose(this.tmpVecA, this.tmpQuatA.identity(), this.tmpScale);
      this.mhrJointInstances.setMatrixAt(idx, this.tmpMat4);
    }
    this.mhrJointInstances.instanceMatrix.needsUpdate = true;

    for (let idx = 0; idx < this.mhrBonePairs.length; idx++) {
      const [pa, ch] = this.mhrBonePairs[idx];
      this.tmpVecA.setFromMatrixPosition(this.mhrBones[pa].matrixWorld).applyMatrix4(this.tmpInvRoot);
      this.tmpVecB.setFromMatrixPosition(this.mhrBones[ch].matrixWorld).applyMatrix4(this.tmpInvRoot);
      this.tmpDir.subVectors(this.tmpVecB, this.tmpVecA);
      const len = this.tmpDir.length();
      if (len < 1e-4) {
        this.tmpScale.setScalar(0);
        this.tmpMat4.compose(this.tmpVecA, this.tmpQuatA.identity(), this.tmpScale);
      } else {
        this.tmpDir.divideScalar(len);
        this.tmpQuatA.setFromUnitVectors(this.tmpUp, this.tmpDir);
        const mid = this.tmpPosA.addVectors(this.tmpVecA, this.tmpVecB).multiplyScalar(0.5);
        const isFinger = /thumb|index|middle|ring|pinky/.test(names[ch]);
        const thickness = isFinger ? 0.45 : 1.0;
        this.tmpScale.set(thickness, len, thickness);
        this.tmpMat4.compose(mid, this.tmpQuatA, this.tmpScale);
      }
      this.mhrBoneInstances.setMatrixAt(idx, this.tmpMat4);
    }
    this.mhrBoneInstances.instanceMatrix.needsUpdate = true;
  }

  public getWebGLCanvas(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  public drawHudOverlay(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    options?: { includeCaption?: boolean }
  ): void {
    if (!this.ready || !this.showHudLabels) return;
    const osimClip = this.getActiveOpenSimClip();
    const mhrClip = this.getActiveMhrClip();

    const projectTo2D = (worldPos: THREE.Vector3) => {
      const p = worldPos.clone().project(this.camera);
      if (p.z > 1) return null;
      return { x: (p.x * 0.5 + 0.5) * width, y: (-p.y * 0.5 + 0.5) * height };
    };

    const drawBadge = (x: number, y: number, title: string, sub: string, border: string, textColor: string) => {
      ctx.save();
      ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
      const w1 = ctx.measureText(title).width;
      ctx.font = '500 10.5px -apple-system, BlinkMacSystemFont, sans-serif';
      const w2 = ctx.measureText(sub).width;
      const bw = Math.max(w1, w2) + 20;
      const bh = 38;
      const bx = THREE.MathUtils.clamp(x - bw / 2, 10, width - bw - 10);
      const by = THREE.MathUtils.clamp(y - bh - 12, 46, height - bh - 70);
      ctx.fillStyle = 'rgba(11, 16, 26, 0.84)';
      ctx.strokeStyle = border;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = textColor;
      ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillText(title, bx + 10, by + 16);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '500 10.5px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillText(sub, bx + 10, by + 31);
      ctx.restore();
    };

    if (this.osimGroup.visible && this.osimPivots.torso) {
      const headW = new THREE.Vector3();
      this.osimPivots.torso.getWorldPosition(headW);
      headW.y += 0.68;
      const pt = projectTo2D(headW);
      if (pt) {
        drawBadge(
          pt.x,
          pt.y,
          '方案 1 · OpenSim 4.6',
          `22刚体/81块CT骨 · 滑移 ${osimClip?.metrics.footSlideMm ?? 0}mm`,
          'rgba(56, 189, 248, 0.7)',
          '#7dd3fc'
        );
      }
    }

    if (this.mhrGroup.visible && this.mhrManifest) {
      const headBone = this.mhrBones[this.mhrManifest.keyJointIndices.c_head];
      if (headBone) {
        const headW = new THREE.Vector3();
        headBone.getWorldPosition(headW);
        headW.y += 0.28;
        const pt = projectTo2D(headW);
        if (pt) {
          drawBadge(
            pt.x,
            pt.y,
            '方案 3 · Meta MHR v1.2',
            `127关节+体表 · MPJPE ${mhrClip?.metrics.mpjpeMm ?? 0}mm`,
            'rgba(167, 139, 250, 0.75)',
            '#ddd6fe'
          );
        }
      }
    }

    if (options?.includeCaption && osimClip) {
      ctx.save();
      ctx.fillStyle = 'rgba(11, 16, 24, 0.78)';
      ctx.fillRect(16, 14, 295, 28);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillText(`OsteoFit 3D 对比 · ${osimClip.name}`, 24, 32);
      ctx.restore();
    }
  }

  private handleResize(): void {
    const w = Math.max(300, this.container.clientWidth);
    const h = Math.max(300, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.hudCanvas.width = Math.round(w * dpr);
    this.hudCanvas.height = Math.round(h * dpr);
    this.hudCanvas.style.width = `${w}px`;
    this.hudCanvas.style.height = `${h}px`;
  }

  public renderNow(): void {
    if (this.disposed) return;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.hudCanvas.width / dpr;
    const h = this.hudCanvas.height / dpr;
    this.hudCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.hudCtx.clearRect(0, 0, w, h);
    this.drawHudOverlay(this.hudCtx, w, h);
  }

  public getCanvasDataUrl(mimeType = 'image/png'): string {
    this.renderNow();
    return this.renderer.domElement.toDataURL(mimeType);
  }

  private startLoop(): void {
    const tick = () => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(tick);

      if (this.camAnimActive) {
        this.camera.position.lerp(this.camTargetPos, 0.14);
        this.controls.target.lerp(this.camTargetLook, 0.14);
        if (this.camera.position.distanceTo(this.camTargetPos) < 0.01) {
          this.camAnimActive = false;
        }
      }

      this.renderNow();
    };
    tick();
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    disposeBoneMaterialSet(this.mats);
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
