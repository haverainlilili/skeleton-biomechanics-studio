import * as THREE from 'three';

export interface BoneMaterialSet {
  bone: THREE.MeshStandardMaterial;
  boneDark: THREE.MeshStandardMaterial;
  cartilage: THREE.MeshStandardMaterial;
  cavity: THREE.MeshStandardMaterial;
  selectedBone: THREE.MeshStandardMaterial;
  hoveredBone: THREE.MeshStandardMaterial;
  muscleActive: THREE.MeshStandardMaterial;
  muscleIdle: THREE.MeshStandardMaterial;
  metal: THREE.MeshStandardMaterial;
  rubber: THREE.MeshStandardMaterial;
  textures: THREE.Texture[];
}

function createBoneCanvasTextures(): { map: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture } {
  const size = 512;

  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const cCtx = colorCanvas.getContext('2d')!;

  // Base warm ivory
  cCtx.fillStyle = '#eae2d0';
  cCtx.fillRect(0, 0, size, size);

  // Subtle organic trabecular mottling
  let seed = 1337;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  for (let i = 0; i < 420; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 6 + rand() * 34;
    const grad = cCtx.createRadialGradient(x, y, 0, x, y, r);
    const warm = rand() > 0.5;
    grad.addColorStop(0, warm ? 'rgba(210, 194, 165, 0.16)' : 'rgba(248, 244, 234, 0.14)');
    grad.addColorStop(1, 'rgba(234, 226, 208, 0)');
    cCtx.fillStyle = grad;
    cCtx.beginPath();
    cCtx.arc(x, y, r, 0, Math.PI * 2);
    cCtx.fill();
  }

  // Fibrous longitudinal Haversian striations
  for (let i = 0; i < 650; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const len = 18 + rand() * 85;
    cCtx.strokeStyle = rand() > 0.45 ? 'rgba(175, 160, 134, 0.12)' : 'rgba(255, 252, 245, 0.12)';
    cCtx.lineWidth = 0.6 + rand() * 1.2;
    cCtx.beginPath();
    cCtx.moveTo(x, y);
    cCtx.lineTo(x + (rand() - 0.5) * 4, y + len);
    cCtx.stroke();
  }

  // Fine mineral pores
  for (let i = 0; i < 900; i++) {
    const x = rand() * size;
    const y = rand() * size;
    cCtx.fillStyle = 'rgba(140, 126, 102, 0.10)';
    cCtx.fillRect(x, y, 1.3, 1.3);
  }

  // Bump/roughness map
  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;
  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, size, size);

  for (let i = 0; i < 800; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const len = 12 + rand() * 65;
    bCtx.strokeStyle = rand() > 0.5 ? 'rgba(205,205,205,0.18)' : 'rgba(65,65,65,0.18)';
    bCtx.lineWidth = 0.8 + rand() * 1.3;
    bCtx.beginPath();
    bCtx.moveTo(x, y);
    bCtx.lineTo(x + (rand() - 0.5) * 3, y + len);
    bCtx.stroke();
  }

  for (let i = 0; i < 1200; i++) {
    const x = rand() * size;
    const y = rand() * size;
    bCtx.fillStyle = 'rgba(40,40,40,0.22)';
    bCtx.fillRect(x, y, 1.4, 1.4);
  }

  const map = new THREE.CanvasTexture(colorCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;

  return { map, bumpMap };
}

export function createBoneMaterialSet(): BoneMaterialSet {
  const { map, bumpMap } = createBoneCanvasTextures();

  const bone = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map,
    bumpMap,
    bumpScale: 0.004,
    roughness: 0.52,
    metalness: 0.04,
  });

  const boneDark = new THREE.MeshStandardMaterial({
    color: 0xcfc4ae,
    map,
    bumpMap,
    bumpScale: 0.0045,
    roughness: 0.60,
    metalness: 0.03,
  });

  const cartilage = new THREE.MeshStandardMaterial({
    color: 0xcdd7df,
    roughness: 0.30,
    metalness: 0.05,
  });

  const cavity = new THREE.MeshStandardMaterial({
    color: 0x1c1a18,
    roughness: 0.92,
    metalness: 0.0,
  });

  const selectedBone = new THREE.MeshStandardMaterial({
    color: 0xf4efe3,
    map,
    bumpMap,
    bumpScale: 0.004,
    roughness: 0.42,
    metalness: 0.06,
    emissive: new THREE.Color(0x0ea5e9),
    emissiveIntensity: 0.38,
  });

  const hoveredBone = new THREE.MeshStandardMaterial({
    color: 0xf1ebe0,
    map,
    bumpMap,
    bumpScale: 0.004,
    roughness: 0.46,
    metalness: 0.05,
    emissive: new THREE.Color(0x38bdf8),
    emissiveIntensity: 0.18,
  });

  const muscleActive = new THREE.MeshStandardMaterial({
    color: 0xef4444,
    emissive: new THREE.Color(0xdc2626),
    emissiveIntensity: 0.35,
    roughness: 0.45,
    metalness: 0.05,
    transparent: true,
    opacity: 0.44,
    depthWrite: false,
  });

  const muscleIdle = new THREE.MeshStandardMaterial({
    color: 0x991b1b,
    roughness: 0.65,
    metalness: 0.02,
    transparent: true,
    opacity: 0.10,
    depthWrite: false,
  });

  const metal = new THREE.MeshStandardMaterial({
    color: 0xa1a8b3,
    roughness: 0.28,
    metalness: 0.85,
  });

  const rubber = new THREE.MeshStandardMaterial({
    color: 0x1e222a,
    roughness: 0.72,
    metalness: 0.12,
  });

  return {
    bone,
    boneDark,
    cartilage,
    cavity,
    selectedBone,
    hoveredBone,
    muscleActive,
    muscleIdle,
    metal,
    rubber,
    textures: [map, bumpMap],
  };
}

export function disposeBoneMaterialSet(set: BoneMaterialSet): void {
  set.bone.dispose();
  set.boneDark.dispose();
  set.cartilage.dispose();
  set.cavity.dispose();
  set.selectedBone.dispose();
  set.hoveredBone.dispose();
  set.muscleActive.dispose();
  set.muscleIdle.dispose();
  set.metal.dispose();
  set.rubber.dispose();
  for (const tex of set.textures) {
    tex.dispose();
  }
}
