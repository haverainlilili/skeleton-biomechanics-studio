import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { createNeutralPose, JOINT_META_MAP } from '../data/joints';
import {
  BiomechanicsTelemetry,
  CameraPreset,
  ExercisePreset,
  GroundContactMode,
  GroundMode,
  JointId,
  MotionSourceType,
  Pose,
  PostureModifiers,
  VisualOptions,
} from '../types/skeleton';
import { BoneMaterialSet, createBoneMaterialSet, disposeBoneMaterialSet } from './BoneMaterials';
import { loadMedicalSkeleton } from './MedicalSkeletonLoader';
import { DeskBreakCatalogItem, MotionLibraryManager } from './MotionRetargeter';
import { SkeletonRig } from './SkeletonRig';

export interface SceneCallbacks {
  onSelectJoint: (id: JointId | null) => void;
  onHoverJoint: (id: JointId | null, boneName: string | null, x: number, y: number) => void;
  onSkeletonReady?: (catalog: { deskBreak: DeskBreakCatalogItem[]; mesh2Motion: string[] }) => void;
  onSkeletonError?: (msg: string) => void;
}

export interface HudRenderMeta {
  exerciseName: string;
  amplitude: number;
  showAngles: boolean;
}

const MAX_TRAIL_POINTS = 90;

interface TrailBuffer {
  points: THREE.Vector3[];
  line: THREE.Line;
  geometry: THREE.BufferGeometry;
  positions: Float32Array;
}

export class SceneManager {
  private readonly container: HTMLElement;
  private readonly hudCanvas: HTMLCanvasElement;
  private readonly hudCtx: CanvasRenderingContext2D;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly mats: BoneMaterialSet;
  private readonly motionLib: MotionLibraryManager = new MotionLibraryManager();
  private rig: SkeletonRig | null = null;
  private readonly gridHelper: THREE.GridHelper;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private readonly callbacks: SceneCallbacks;

  private readonly trailGroup = new THREE.Group();
  private readonly trails: TrailBuffer[] = [];
  private readonly comGroup = new THREE.Group();
  private readonly comSphere: THREE.Mesh;
  private readonly comRing: THREE.Mesh;
  private readonly comLineGeo: THREE.BufferGeometry;
  private readonly comLinePositions = new Float32Array(6);

  private camAnimActive = false;
  private readonly camTargetPos = new THREE.Vector3();
  private readonly camTargetLook = new THREE.Vector3(0, 0.98, 0);

  private downX = 0;
  private downY = 0;
  private currentPose: Pose | null = null;
  private currentSelectedJoint: JointId | null = null;
  private currentVisuals: VisualOptions = {
    showAngles: true,
    showTrail: true,
    showCoM: true,
    showMuscles: false,
    showGrid: true,
    equipment: 'none',
  };
  private currentActiveMuscles: string[] = [];
  private currentMeta: HudRenderMeta = {
    exerciseName: '',
    amplitude: 1,
    showAngles: true,
  };

  private resizeObserver: ResizeObserver;
  private rafId = 0;
  private disposed = false;

  constructor(container: HTMLElement, hudCanvas: HTMLCanvasElement, callbacks: SceneCallbacks) {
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
    this.scene.fog = new THREE.Fog(0x0b1018, 7.5, 18);

    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.08, 40);
    this.camera.position.set(2.15, 1.56, 3.55);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0.98, 0);
    this.controls.minDistance = 0.65;
    this.controls.maxDistance = 6.5;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.addEventListener('start', () => {
      this.camAnimActive = false;
    });

    const hemi = new THREE.HemisphereLight(0xd4e8ff, 0x1b2434, 0.90);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff6e9, 2.25);
    keyLight.position.set(2.4, 4.4, 2.9);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 12;
    keyLight.shadow.camera.left = -1.8;
    keyLight.shadow.camera.right = 1.8;
    keyLight.shadow.camera.top = 2.4;
    keyLight.shadow.camera.bottom = -0.6;
    keyLight.shadow.bias = -0.0005;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 1.10);
    rimLight.position.set(-2.6, 2.8, -2.5);
    this.scene.add(rimLight);

    const fillLight = new THREE.DirectionalLight(0xfff1de, 0.58);
    fillLight.position.set(0, 1.3, 3.2);
    this.scene.add(fillLight);

    const floorGeo = new THREE.CircleGeometry(3.2, 64);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x111722,
      roughness: 0.88,
      metalness: 0.08,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this.scene.add(floor);

    this.gridHelper = new THREE.GridHelper(6, 24, 0x26415e, 0x182232);
    this.gridHelper.position.y = 0.001;
    this.scene.add(this.gridHelper);

    this.mats = createBoneMaterialSet();

    const trailColors = [0x38bdf8, 0x34d399, 0xfbbf24];
    for (const color of trailColors) {
      const positions = new Float32Array(MAX_TRAIL_POINTS * 3);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geometry.setDrawRange(0, 0);
      const material = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: 0.78,
      });
      const line = new THREE.Line(geometry, material);
      line.frustumCulled = false;
      this.trailGroup.add(line);
      this.trails.push({ points: [], line, geometry, positions });
    }
    this.scene.add(this.trailGroup);

    this.comSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.026, 12, 10),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b })
    );
    this.comGroup.add(this.comSphere);

    this.comRing = new THREE.Mesh(
      new THREE.RingGeometry(0.055, 0.075, 28),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.8 })
    );
    this.comRing.rotation.x = -Math.PI / 2;
    this.comRing.position.y = 0.004;
    this.comGroup.add(this.comRing);

    this.comLineGeo = new THREE.BufferGeometry();
    this.comLineGeo.setAttribute('position', new THREE.BufferAttribute(this.comLinePositions, 3));
    const comLine = new THREE.Line(
      this.comLineGeo,
      new THREE.LineDashedMaterial({ color: 0xf59e0b, dashSize: 0.05, gapSize: 0.035, transparent: true, opacity: 0.75 })
    );
    comLine.computeLineDistances();
    this.comGroup.add(comLine);
    this.scene.add(this.comGroup);

    // Load BodyParts3D medical CT skeleton + open-source MoCap/baked animation libraries in parallel
    Promise.all([loadMedicalSkeleton(this.mats), this.motionLib.loadBuiltInLibraries()])
      .then(([built]) => {
        if (this.disposed) return;
        this.rig = new SkeletonRig(built, this.mats, this.motionLib);
        this.scene.add(built.root);
        this.scene.add(built.barbell);
        this.rig.setEquipment(this.currentVisuals.equipment);
        this.rig.setMuscleHighlight(this.currentActiveMuscles, this.currentVisuals.showMuscles);
        this.rig.setSelectedJoint(this.currentSelectedJoint);
        this.callbacks.onSkeletonReady?.({
          deskBreak: this.motionLib.deskBreakCatalog,
          mesh2Motion: this.motionLib.mesh2MotionClipNames,
        });
      })
      .catch((err) => {
        if (this.disposed) return;
        this.callbacks.onSkeletonError?.(err instanceof Error ? err.message : '骨骼或动作库加载失败');
      });

    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', this.handlePointerDown);
    dom.addEventListener('pointermove', this.handlePointerMove);
    dom.addEventListener('pointerup', this.handlePointerUp);
    dom.addEventListener('pointerleave', this.handlePointerLeave);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
    this.handleResize();

    this.startLoop();
  }

  public isReady(): boolean {
    return this.rig !== null;
  }

  public getWebGLCanvas(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  public async importMotionFile(file: File): Promise<ExercisePreset[]> {
    const imported = await this.motionLib.loadLocalMotionFile(file);
    const neutral = createNeutralPose();
    return imported.map((item, idx) => ({
      id: item.clipName,
      name: imported.length > 1 ? `${file.name.replace(/\.[^.]+$/, '')} #${idx + 1}` : file.name.replace(/\.[^.]+$/, ''),
      enName: item.clipName,
      category: '全部开源',
      sourceCredit: '用户导入动捕 (BVH/GLB)',
      biomechanicsSource: '外部动捕重定向至 BodyParts3D',
      description: `已将本地文件 ${file.name} 重定向至医学 CT 骨骼，支持自由调节角度与错误姿势叠加。`,
      targetMuscles: ['核心肌群'],
      recommendedEquipment: 'none',
      groundMode: 'feet',
      motionRef: {
        source: 'uploaded',
        clipName: item.clipName,
        duration: item.duration,
        groundContact: 'all',
      },
      keyframes: [
        { id: `${item.clipName}-0`, name: '起始帧', duration: item.duration * 0.5, pose: neutral },
        { id: `${item.clipName}-1`, name: '动作中段', duration: item.duration * 0.5, pose: neutral },
      ],
    }));
  }

  public updateRetargetedClip(
    source: MotionSourceType,
    clipName: string,
    phase: number,
    amplitude: number,
    groundContact: GroundContactMode,
    modifiers: PostureModifiers,
    jointOffsets: Pose,
    recordTrail: boolean
  ): { pose: Pose; telemetry: BiomechanicsTelemetry } | null {
    if (!this.rig) return null;
    const res = this.rig.applyRetargetedClip(
      source,
      clipName,
      phase,
      amplitude,
      groundContact,
      modifiers,
      jointOffsets
    );
    if (!res) return null;
    this.currentPose = res.pose;
    this.updateTrailsAndCoM(recordTrail);
    return res;
  }

  public updatePose(pose: Pose, groundMode: GroundMode, recordTrail: boolean): BiomechanicsTelemetry | null {
    this.currentPose = pose;
    if (!this.rig) return null;
    const telemetry = this.rig.applyPose(pose, groundMode);
    this.updateTrailsAndCoM(recordTrail);
    return telemetry;
  }

  private updateTrailsAndCoM(recordTrail: boolean): void {
    if (!this.rig) return;
    if (recordTrail && this.currentVisuals.showTrail) {
      const m = this.rig.built.markers;
      const targets = [m.palmL, m.palmR, this.rig.built.joints.hips];
      for (let i = 0; i < targets.length; i++) {
        const pos = new THREE.Vector3();
        targets[i].getWorldPosition(pos);
        const tb = this.trails[i];
        const last = tb.points[tb.points.length - 1];
        if (!last || last.distanceToSquared(pos) > 0.00018) {
          tb.points.push(pos);
          if (tb.points.length > MAX_TRAIL_POINTS) {
            tb.points.shift();
          }
          for (let k = 0; k < tb.points.length; k++) {
            tb.positions[k * 3] = tb.points[k].x;
            tb.positions[k * 3 + 1] = tb.points[k].y;
            tb.positions[k * 3 + 2] = tb.points[k].z;
          }
          tb.geometry.attributes.position.needsUpdate = true;
          tb.geometry.setDrawRange(0, tb.points.length);
        }
      }
    }

    const com = this.rig.getCenterOfMass();
    this.comSphere.position.copy(com);
    this.comRing.position.set(com.x, 0.004, com.z);
    this.comLinePositions[0] = com.x;
    this.comLinePositions[1] = com.y;
    this.comLinePositions[2] = com.z;
    this.comLinePositions[3] = com.x;
    this.comLinePositions[4] = 0.004;
    this.comLinePositions[5] = com.z;
    this.comLineGeo.attributes.position.needsUpdate = true;
  }

  public setVisualOptions(opts: VisualOptions, activeMuscles: string[]): void {
    this.currentVisuals = opts;
    this.currentActiveMuscles = activeMuscles;
    this.gridHelper.visible = opts.showGrid;
    this.trailGroup.visible = opts.showTrail;
    this.comGroup.visible = opts.showCoM;
    this.rig?.setEquipment(opts.equipment);
    this.rig?.setMuscleHighlight(activeMuscles, opts.showMuscles);
    this.currentMeta.showAngles = opts.showAngles;
  }

  public setHudMeta(exerciseName: string, amplitude: number): void {
    this.currentMeta.exerciseName = exerciseName;
    this.currentMeta.amplitude = amplitude;
  }

  public setSelectedJoint(id: JointId | null): void {
    this.currentSelectedJoint = id;
    this.rig?.setSelectedJoint(id);
  }

  public clearTrails(): void {
    for (const tb of this.trails) {
      tb.points.length = 0;
      tb.geometry.setDrawRange(0, 0);
    }
  }

  public setCameraPreset(preset: CameraPreset): void {
    this.camTargetLook.set(0, 0.98, 0);
    switch (preset) {
      case 'front':
        this.camTargetPos.set(0, 1.18, 3.65);
        break;
      case 'side':
        this.camTargetPos.set(3.65, 1.16, 0.05);
        break;
      case 'back':
        this.camTargetPos.set(0, 1.18, -3.65);
        break;
      case 'top':
        this.camTargetPos.set(0, 3.55, 0.45);
        this.camTargetLook.set(0, 0.72, 0);
        break;
      case 'threeQuarter':
      default:
        this.camTargetPos.set(2.15, 1.56, 3.55);
        break;
    }
    this.camAnimActive = true;
  }

  public drawHudOverlay(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    options?: { includeCaption?: boolean }
  ): void {
    ctx.clearRect(0, 0, width, height);

    if (this.currentVisuals.showAngles && this.currentPose && this.rig) {
      const pose = this.currentPose;
      const candidates: { id: JointId; label: string; angle: number; priority: number }[] = [];

      const pushIfActive = (id: JointId, label: string, val: number, threshold = 14) => {
        const abs = Math.abs(val);
        if (abs >= threshold) {
          candidates.push({ id, label, angle: Math.round(val), priority: abs });
        }
      };

      pushIfActive('hips', '骨盆', pose.hips.x, 10);
      pushIfActive('hipL', '左髋', Math.max(Math.abs(pose.hipL.x), Math.abs(pose.hipL.z)), 15);
      pushIfActive('hipR', '右髋', Math.max(Math.abs(pose.hipR.x), Math.abs(pose.hipR.z)), 15);
      pushIfActive('kneeL', '左膝', pose.kneeL.x, 12);
      pushIfActive('kneeR', '右膝', pose.kneeR.x, 12);
      pushIfActive('shoulderL', '左肩', Math.max(Math.abs(pose.shoulderL.x), Math.abs(pose.shoulderL.z)), 22);
      pushIfActive('shoulderR', '右肩', Math.max(Math.abs(pose.shoulderR.x), Math.abs(pose.shoulderR.z)), 22);
      pushIfActive('elbowL', '左肘', pose.elbowL.x, 20);
      pushIfActive('elbowR', '右肘', pose.elbowR.x, 20);

      candidates.sort((a, b) => b.priority - a.priority);
      const picked = candidates.slice(0, 6);

      ctx.save();
      ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      ctx.textBaseline = 'middle';

      const worldPos = new THREE.Vector3();
      const placedRects: { x: number; y: number; w: number; h: number }[] = [];

      for (const item of picked) {
        this.rig.getJointWorldPosition(item.id, worldPos);
        worldPos.project(this.camera);
        if (worldPos.z > 1) continue;

        const sx = (worldPos.x * 0.5 + 0.5) * width;
        const sy = (-worldPos.y * 0.5 + 0.5) * height;
        if (sx < 16 || sx > width - 16 || sy < 16 || sy > height - 16) continue;

        const text = `${item.label} ${item.angle}°`;
        const tw = ctx.measureText(text).width;
        const pw = tw + 18;
        const ph = 24;

        let bx = sx + 14;
        let by = sy - ph * 0.5;
        if (bx + pw > width - 12) bx = sx - pw - 14;

        for (const r of placedRects) {
          if (bx < r.x + r.w && bx + pw > r.x && by < r.y + r.h && by + ph > r.y) {
            by = r.y + r.h + 5;
          }
        }
        placedRects.push({ x: bx, y: by, w: pw, h: ph });

        ctx.beginPath();
        ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = '#38bdf8';
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(bx < sx ? bx + pw : bx, by + ph * 0.5);
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.fillStyle = 'rgba(15, 23, 42, 0.84)';
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, by, pw, ph, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#e2e8f0';
        ctx.fillText(text, bx + 9, by + ph * 0.5 + 0.5);
      }
      ctx.restore();
    }

    if (options?.includeCaption && this.currentMeta.exerciseName) {
      ctx.save();
      const label = `${this.currentMeta.exerciseName}  ·  幅度 ${Math.round(this.currentMeta.amplitude * 100)}%`;
      ctx.font = '600 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      const w = ctx.measureText(label).width + 24;
      ctx.fillStyle = 'rgba(11, 16, 24, 0.78)';
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(18, 18, w, 32, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#f8fafc';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, 30, 34.5);
      ctx.restore();
    }
  }

  private pickJointAt(clientX: number, clientY: number): { id: JointId; boneName: string | null } | null {
    if (!this.rig) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;

    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hits = this.raycaster.intersectObject(this.rig.built.root, true);
    for (const hit of hits) {
      if (hit.object.userData?.selectableBone && hit.object.userData?.jointId) {
        return {
          id: hit.object.userData.jointId as JointId,
          boneName: (hit.object.userData.boneName as string) || null,
        };
      }
    }
    return null;
  }

  private handlePointerDown = (e: PointerEvent) => {
    this.downX = e.clientX;
    this.downY = e.clientY;
  };

  private handlePointerMove = (e: PointerEvent) => {
    const hit = this.pickJointAt(e.clientX, e.clientY);
    this.rig?.setHoveredJoint(hit?.id ?? null);
    this.renderer.domElement.style.cursor = hit ? 'pointer' : 'grab';
    this.callbacks.onHoverJoint(hit?.id ?? null, hit?.boneName ?? null, e.clientX, e.clientY);
  };

  private handlePointerUp = (e: PointerEvent) => {
    const dist = Math.hypot(e.clientX - this.downX, e.clientY - this.downY);
    if (dist < 5) {
      const hit = this.pickJointAt(e.clientX, e.clientY);
      const id = hit?.id ?? null;
      this.currentSelectedJoint = id;
      this.rig?.setSelectedJoint(id);
      this.callbacks.onSelectJoint(id);
    }
  };

  private handlePointerLeave = () => {
    this.rig?.setHoveredJoint(null);
    this.callbacks.onHoverJoint(null, null, 0, 0);
  };

  private handleResize = () => {
    if (this.disposed) return;
    const width = Math.max(200, this.container.clientWidth);
    const height = Math.max(200, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.hudCanvas.width = Math.round(width * dpr);
    this.hudCanvas.height = Math.round(height * dpr);
    this.hudCanvas.style.width = `${width}px`;
    this.hudCanvas.style.height = `${height}px`;
    this.hudCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };

  private startLoop(): void {
    const tick = () => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(tick);

      if (this.camAnimActive) {
        this.camera.position.lerp(this.camTargetPos, 0.12);
        this.controls.target.lerp(this.camTargetLook, 0.12);
        if (
          this.camera.position.distanceToSquared(this.camTargetPos) < 0.0004 &&
          this.controls.target.distanceToSquared(this.camTargetLook) < 0.0004
        ) {
          this.camAnimActive = false;
        }
      }

      this.controls.update();
      this.renderer.render(this.scene, this.camera);

      const width = this.container.clientWidth;
      const height = this.container.clientHeight;
      if (width > 0 && height > 0) {
        this.drawHudOverlay(this.hudCtx, width, height);
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener('pointerdown', this.handlePointerDown);
    dom.removeEventListener('pointermove', this.handlePointerMove);
    dom.removeEventListener('pointerup', this.handlePointerUp);
    dom.removeEventListener('pointerleave', this.handlePointerLeave);
    this.controls.dispose();
    disposeBoneMaterialSet(this.mats);
    this.renderer.dispose();
    if (dom.parentElement === this.container) {
      this.container.removeChild(dom);
    }
  }
}

export function getJointDisplayName(id: JointId | null): string {
  if (!id) return '';
  return JOINT_META_MAP[id]?.name ?? id;
}
