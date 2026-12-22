import * as THREE from 'three';

type Disposable = { dispose(): void };

function makeCanvasTexture(
  width: number,
  height: number,
  fallback: [number, number, number],
  draw: (ctx: CanvasRenderingContext2D) => void
): THREE.Texture {
  const canvas = typeof document === 'undefined' ? null : document.createElement('canvas');
  let map: THREE.Texture;
  if (canvas) {
    canvas.width = width;
    canvas.height = height;
    draw(canvas.getContext('2d')!);
    map = new THREE.CanvasTexture(canvas);
  } else {
    map = new THREE.DataTexture(new Uint8Array([...fallback, 255]), 1, 1);
  }
  map.colorSpace = THREE.SRGBColorSpace;
  map.needsUpdate = true;
  return map;
}

/**
 * Clean light anti-static laboratory epoxy floor with calibrated 0.50 m grid ticks
 * and subtle architectural tile seams (1 unit = 1.00 m exact).
 */
export function createLabFloorTexture(tileCount: number, anisotropy: number): THREE.Texture {
  const size = 1024;
  const tile = size / tileCount;
  const map = makeCanvasTexture(size, size, [224, 231, 238], (ctx) => {
    ctx.fillStyle = '#dde5ec';
    ctx.fillRect(0, 0, size, size);

    // Subtle alternating matte epoxy tile shade for spatial depth perception
    for (let z = 0; z < tileCount; z++) {
      for (let x = 0; x < tileCount; x++) {
        const alt = (x + z) % 2 === 0;
        ctx.fillStyle = alt ? '#e4ebf1' : '#dbe3eb';
        ctx.fillRect(x * tile + 1, z * tile + 1, tile - 2, tile - 2);

        // Micro anti-static speckle
        ctx.fillStyle = alt ? 'rgba(71, 85, 105, 0.04)' : 'rgba(255, 255, 255, 0.08)';
        ctx.fillRect(x * tile + 10, z * tile + 10, 2, 2);
        ctx.fillRect(x * tile + tile - 16, z * tile + 22, 2, 2);
        ctx.fillRect(x * tile + 30, z * tile + tile - 18, 2, 2);

        // Subtle inner cross-tick at 0.25 m intervals
        ctx.strokeStyle = 'rgba(100, 116, 139, 0.14)';
        ctx.lineWidth = 1;
        const cx = x * tile + tile / 2;
        const cz = z * tile + tile / 2;
        ctx.beginPath();
        ctx.moveTo(cx - 5, cz);
        ctx.lineTo(cx + 5, cz);
        ctx.moveTo(cx, cz - 5);
        ctx.lineTo(cx, cz + 5);
        ctx.stroke();
      }
    }

    // Crisp 0.50 m calibration grid lines
    ctx.strokeStyle = 'rgba(71, 85, 105, 0.28)';
    ctx.lineWidth = 2;
    for (let i = 0; i <= tileCount; i++) {
      const p = i * tile;
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, size);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(size, p);
      ctx.stroke();
    }

    // Center datum axes (X=0, Z=0) in subtle lab teal/gold-slate
    const mid = size / 2;
    ctx.strokeStyle = 'rgba(14, 116, 144, 0.38)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(mid, 0);
    ctx.lineTo(mid, size);
    ctx.moveTo(0, mid);
    ctx.lineTo(size, mid);
    ctx.stroke();

    // Scale label on floor edge (4.00 m x 4.00 m · 1:1)
    ctx.fillStyle = 'rgba(30, 41, 59, 0.55)';
    ctx.font = 'bold 20px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('TỈ LỆ 1:1 · 4.00 m × 4.00 m · LƯỚI 0.50 m', mid, size - 24);
  });
  map.anisotropy = anisotropy;
  return map;
}

/**
 * Clean modular lab wall panel texture (brushed white powder-coat with datum ruler band).
 */
function createLabWallPanelTexture(anisotropy: number): THREE.Texture {
  const map = makeCanvasTexture(1024, 192, [235, 240, 245], (ctx) => {
    const bg = ctx.createLinearGradient(0, 0, 0, 192);
    bg.addColorStop(0, '#f4f7fa');
    bg.addColorStop(0.62, '#e8eef3');
    bg.addColorStop(1, '#cfd9e2');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 1024, 192);

    // Modular panel seams & mounting rivets
    for (let x = 0; x < 1024; x += 128) {
      ctx.fillStyle = '#cbd5e1';
      ctx.fillRect(x, 0, 2, 192);
      ctx.fillStyle = '#94a3b8';
      ctx.fillRect(x + 12, 16, 4, 4);
      ctx.fillRect(x + 112, 16, 4, 4);
      ctx.fillRect(x + 12, 172, 4, 4);
      ctx.fillRect(x + 112, 172, 4, 4);
    }

    // Subtle calibration band & ruler ticks
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 134, 1024, 18);
    ctx.fillStyle = '#eab308';
    ctx.fillRect(0, 132, 1024, 3);
    for (let x = 0; x < 1024; x += 16) {
      const major = x % 64 === 0;
      ctx.fillStyle = major ? '#facc15' : 'rgba(248, 250, 252, 0.45)';
      ctx.fillRect(x, 135, 2, major ? 12 : 6);
    }

    // Small clean lab stencil markings
    ctx.fillStyle = 'rgba(15, 23, 42, 0.45)';
    ctx.font = 'bold 16px sans-serif';
    ctx.fillText('ROBOTICS LAB · ZONE A', 22, 118);
    ctx.fillText('CALIBRATION 1:1', 534, 118);
  });
  map.anisotropy = anisotropy;
  return map;
}

/**
 * Clean lab instrument screen graphic for the observation bench & featured wall panel.
 */
function createLabScreenTexture(): THREE.Texture {
  return makeCanvasTexture(256, 144, [20, 34, 44], (ctx) => {
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, 256, 144);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.lineWidth = 1;
    for (let x = 16; x < 248; x += 24) {
      ctx.beginPath();
      ctx.moveTo(x, 28);
      ctx.lineTo(x, 128);
      ctx.stroke();
    }
    for (let y = 28; y <= 128; y += 20) {
      ctx.beginPath();
      ctx.moveTo(16, y);
      ctx.lineTo(240, y);
      ctx.stroke();
    }
    ctx.fillStyle = '#facc15';
    ctx.font = 'bold 12px monospace';
    ctx.fillText('APRILTAG & LIDAR MONITOR', 16, 18);

    // Lidar polar ring sketch
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(68, 78, 30, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(68, 78, 16, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#facc15';
    ctx.fillRect(66, 76, 4, 4);

    // Waveform plot
    ctx.strokeStyle = '#eab308';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let x = 116; x <= 238; x += 8) {
      const y = 78 + Math.sin(x * 0.09) * 18 + Math.cos(x * 0.17) * 8;
      if (x === 116) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px monospace';
    ctx.fillText('z = 0.80m   LIDAR 0.40m', 116, 118);
  });
}

/**
 * White/amber calibration stripe for laboratory safety bollards/cases.
 */
function createLabCaseLabelTexture(): THREE.Texture {
  return makeCanvasTexture(256, 256, [238, 242, 246], (ctx) => {
    ctx.fillStyle = '#f1f5f9';
    ctx.fillRect(0, 0, 256, 256);

    // Recessed molded seam
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 8;
    ctx.strokeRect(8, 8, 240, 240);

    // High-contrast industrial yellow calibration band
    ctx.fillStyle = '#facc15';
    ctx.fillRect(16, 108, 224, 34);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(16, 142, 224, 4);

    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 20px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('LAB OBSTACLE', 128, 132);
    ctx.fillStyle = '#475569';
    ctx.font = 'bold 14px monospace';
    ctx.fillText('CALIB. BLOCK · 26cm', 128, 178);
  });
}

export interface LabMazeVisuals {
  group: THREE.Group;
  floorMat: THREE.MeshStandardMaterial;
  skirtMat: THREE.MeshStandardMaterial;
  wallMat: THREE.MeshStandardMaterial;
  addWall: (
    x: number,
    z: number,
    length: number,
    height: number,
    thickness: number,
    rotation: number,
    featured: boolean
  ) => void;
  addPerimeterSurround: (roomSize: number, thickness: number) => void;
  addInnerAcrylicDivider: (
    x: number,
    z: number,
    width: number,
    height: number,
    depth: number
  ) => void;
  addRedBoundaryStrip: (x: number, z: number, w: number, d: number, name: string) => void;
  addLabCaseDetails: (
    parent: THREE.Object3D,
    width: number,
    depth: number,
    height: number
  ) => THREE.Group;
  addLabPylonDetails: (
    parent: THREE.Object3D,
    radius: number,
    height: number
  ) => THREE.Group;
  createStandBaseMat: () => THREE.MeshStandardMaterial;
}

/**
 * Builds the modern bright Robotics Laboratory visual skin for the exact same
 * 4.0 m x 4.0 m physics/sensor room. None of these decorative meshes are passed
 * into getOccluders() or getLidarTargets(), preserving 100% identical sensor behavior.
 */
export function createLabMazeVisuals(
  parentRoot: THREE.Group,
  disposables: Disposable[],
  anisotropy: number,
  castShadows: boolean
): LabMazeVisuals {
  function track<T extends Disposable>(v: T): T {
    disposables.push(v);
    return v;
  }

  const group = new THREE.Group();
  group.name = 'apriltag_lab_visuals';
  parentRoot.add(group);

  const floorTex = track(createLabFloorTexture(8, anisotropy));
  const floorMat = track(
    new THREE.MeshStandardMaterial({
      map: floorTex,
      color: 0xffffff,
      roughness: 0.42,
      metalness: 0.06,
    })
  );

  const skirtMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      roughness: 0.72,
      metalness: 0.05,
    })
  );

  const wallMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xe6edf3,
      roughness: 0.55,
      metalness: 0.08,
    })
  );

  const panelTex = track(createLabWallPanelTexture(anisotropy));
  const panelMat = track(
    new THREE.MeshStandardMaterial({
      map: panelTex,
      roughness: 0.48,
      metalness: 0.12,
    })
  );

  const anodizedAlum = track(
    new THREE.MeshStandardMaterial({
      color: 0xb8c4d0,
      roughness: 0.34,
      metalness: 0.72,
    })
  );

  const darkFrame = track(
    new THREE.MeshStandardMaterial({
      color: 0x1e252d,
      roughness: 0.46,
      metalness: 0.45,
    })
  );

  const safetyYellow = track(
    new THREE.MeshStandardMaterial({
      color: 0xeab308,
      roughness: 0.42,
      metalness: 0.12,
    })
  );

  const benchTopMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xf8fafc,
      roughness: 0.38,
      metalness: 0.05,
    })
  );

  const glassMat = track(
    new THREE.MeshPhysicalMaterial({
      color: 0xcfe8f7,
      roughness: 0.14,
      metalness: 0.04,
      transparent: true,
      opacity: 0.36,
      depthWrite: false,
      side: THREE.DoubleSide,
    })
  );

  const acrylicEdgeMat = track(
    new THREE.MeshBasicMaterial({
      color: 0x0ea5e9,
      transparent: true,
      opacity: 0.5,
    })
  );

  const ledWhite = track(
    new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false })
  );

  const redTapeMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xe11d48,
      emissive: 0x9f1239,
      emissiveIntensity: 0.38,
      roughness: 0.38,
      metalness: 0.05,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    })
  );

  const redLineEdgeMat = track(
    new THREE.MeshBasicMaterial({
      color: 0xfb7185,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
    })
  );

  const screenMat = track(
    new THREE.MeshBasicMaterial({ map: track(createLabScreenTexture()) })
  );

  const caseTex = track(createLabCaseLabelTexture());
  const caseMat = track(
    new THREE.MeshStandardMaterial({
      map: caseTex,
      roughness: 0.44,
      metalness: 0.16,
    })
  );

  const pylonBodyMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xf1f5f9,
      roughness: 0.36,
      metalness: 0.22,
    })
  );

  const cube = track(new THREE.BoxGeometry(1, 1, 1));
  const plane = track(new THREE.PlaneGeometry(1, 1));
  const cyl = track(new THREE.CylinderGeometry(1, 1, 1, 28));

  function box(
    parent: THREE.Object3D,
    material: THREE.Material,
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number
  ): THREE.Mesh {
    const m = new THREE.Mesh(cube, material);
    m.position.set(x, y, z);
    m.scale.set(w, h, d);
    parent.add(m);
    return m;
  }

  function plate(
    parent: THREE.Object3D,
    material: THREE.Material,
    x: number,
    y: number,
    z: number,
    w: number,
    h: number
  ): THREE.Mesh {
    const m = new THREE.Mesh(plane, material);
    m.position.set(x, y, z);
    m.scale.set(w, h, 1);
    parent.add(m);
    return m;
  }

  function addWall(
    x: number,
    z: number,
    length: number,
    height: number,
    thickness: number,
    rotation: number,
    featured: boolean
  ): void {
    const wall = new THREE.Group();
    wall.position.set(x, 0, z);
    wall.rotation.y = rotation;
    group.add(wall);

    const front = thickness / 2;

    // Clean inner panel facing the room
    const inner = plate(wall, panelMat, 0, height / 2, front + 0.001, length, height - 0.03);
    inner.receiveShadow = true;

    // Anodized aluminum top handrail & dark rubberized baseboard
    box(wall, anodizedAlum, 0, height - 0.015, 0, length, 0.03, thickness + 0.018);
    box(wall, darkFrame, 0, 0.02, front + 0.002, length, 0.04, 0.008);

    // Subtle frosted observation glass parapet rising cleanly behind the wall rim
    const glassH = 0.22;
    const glassPanel = plate(wall, glassMat, 0, height + glassH / 2, -front * 0.15, length - 0.08, glassH);
    glassPanel.renderOrder = 3;
    box(wall, anodizedAlum, 0, height + glassH, -front * 0.15, length, 0.018, 0.022);

    // Vertical aluminum mullions
    for (const frac of [-0.485, -0.165, 0.165, 0.485]) {
      const px = frac * length;
      box(wall, anodizedAlum, px, (height + glassH) / 2, front + 0.006, 0.042, height + glassH, 0.022);
      box(wall, safetyYellow, px, 0.18, front + 0.018, 0.016, 0.22, 0.006);
    }

    // Continuous clean overhead LED strip along top inner edge
    for (const frac of [-0.32, 0, 0.32]) {
      box(wall, darkFrame, frac * length, height - 0.06, front + 0.007, 0.56, 0.024, 0.014);
      box(wall, ledWhite, frac * length, height - 0.06, front + 0.016, 0.52, 0.01, 0.006);
    }

    if (featured) {
      // Wall-mounted lab telemetry display console
      box(wall, darkFrame, length * 0.22, 0.34, front + 0.012, 0.44, 0.26, 0.024);
      plate(wall, screenMat, length * 0.22, 0.34, front + 0.026, 0.4, 0.22);
    }
  }

  /**
   * Exterior laboratory benches, instrument cabinets, calibration rack, and floor apron.
   * Strictly placed > ±2.3 m outside the 4×4 m room so raycasts/collisions are never altered.
   */
  function addPerimeterSurround(roomSize: number, thickness: number): void {
    const outer = roomSize / 2 + thickness;

    // Clean recessed outer border walkway apron
    const apronW = roomSize + thickness * 2 + 1.4;
    const apron = box(group, anodizedAlum, 0, -0.006, 0, apronW, 0.006, apronW);
    apron.receiveShadow = true;

    // Subtle yellow perimeter safety line around the exterior lab pad
    const pHalf = outer + 0.58;
    const pLen = pHalf * 2 + 0.03;
    for (const [x, z, w, d] of [
      [0, pHalf, pLen, 0.03],
      [0, -pHalf, pLen, 0.03],
      [pHalf, 0, 0.03, pLen],
      [-pHalf, 0, 0.03, pLen],
    ] as const) {
      box(group, safetyYellow, x, 0.001, z, w, 0.002, d);
    }

    // Two modern laboratory workbenches along +Z side (outside view wall)
    for (const bx of [-1.25, 1.25]) {
      const bench = new THREE.Group();
      bench.position.set(bx, 0, outer + 0.58);
      group.add(bench);

      // Tabletop
      const top = box(bench, benchTopMat, 0, 0.72, 0, 1.65, 0.045, 0.58);
      top.castShadow = castShadows;
      top.receiveShadow = true;
      // Frame legs
      for (const lx of [-0.76, 0.76]) {
        for (const lz of [-0.24, 0.24]) {
          box(bench, darkFrame, lx, 0.36, lz, 0.045, 0.72, 0.045);
        }
      }
      // Lower storage shelf
      box(bench, anodizedAlum, 0, 0.22, 0, 1.48, 0.025, 0.46);
      // Lab diagnostic monitor on tabletop
      box(bench, darkFrame, bx < 0 ? 0.32 : -0.32, 0.96, 0.08, 0.56, 0.34, 0.035);
      plate(bench, screenMat, bx < 0 ? 0.32 : -0.32, 0.96, 0.06, 0.52, 0.3);
      box(bench, anodizedAlum, bx < 0 ? 0.32 : -0.32, 0.77, 0.08, 0.08, 0.06, 0.08);
      // Small anodized calibration box
      box(bench, safetyYellow, bx < 0 ? -0.4 : 0.4, 0.81, -0.04, 0.28, 0.14, 0.22);
    }

    // Two side equipment racks on ±X exterior aisles
    for (const side of [-1, 1]) {
      const rack = new THREE.Group();
      rack.position.set(side * (outer + 0.6), 0, side > 0 ? 1.15 : -1.15);
      group.add(rack);

      const cabinet = box(rack, benchTopMat, 0, 0.58, 0, 0.46, 1.16, 0.84);
      cabinet.castShadow = castShadows;
      cabinet.receiveShadow = true;
      box(rack, anodizedAlum, 0, 1.17, 0, 0.48, 0.025, 0.86);
      for (const dy of [0.35, 0.65, 0.92]) {
        box(rack, darkFrame, -side * 0.235, dy, 0, 0.015, 0.018, 0.68);
        box(rack, safetyYellow, -side * 0.24, dy + 0.05, 0.28, 0.01, 0.024, 0.08);
      }
    }

    // Clean corner gantry posts framing the laboratory testing bay (subtle vertical scale cues)
    const postH = 1.9;
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const px = sx * (outer + 0.06);
        const pz = sz * (outer + 0.06);
        box(group, anodizedAlum, px, postH / 2, pz, 0.075, postH, 0.075);
        box(group, safetyYellow, px, 0.12, pz, 0.082, 0.16, 0.082);
        box(group, darkFrame, px, postH + 0.02, pz, 0.1, 0.04, 0.1);
      }
    }
  }

  function addInnerAcrylicDivider(
    x: number,
    z: number,
    width: number,
    height: number,
    depth: number
  ): void {
    const div = new THREE.Group();
    div.position.set(x, 0, z);
    group.add(div);

    // Low anodized base plinth & top cap
    box(div, anodizedAlum, 0, 0.03, 0, width, 0.06, depth);
    box(div, anodizedAlum, 0, height - 0.014, 0, width, 0.028, depth);

    // Clear polycarbonate lab divider panel
    const pane = box(div, glassMat, 0, height / 2 + 0.015, 0, width - 0.08, height - 0.09, 0.016);
    pane.renderOrder = 3;
    // Crisp cyan optical edge tint on top edge
    box(div, acrylicEdgeMat, 0, height - 0.032, 0, width - 0.08, 0.008, 0.018);

    // End & center aluminum uprights with yellow safety collar
    const postX = width / 2 - 0.025;
    for (const px of [-postX, 0, postX]) {
      box(div, anodizedAlum, px, height / 2, 0, 0.04, height, depth + 0.006);
      box(div, safetyYellow, px, 0.09, 0, 0.044, 0.035, depth + 0.01);
    }
  }

  function addRedBoundaryStrip(
    x: number,
    z: number,
    w: number,
    d: number,
    name: string
  ): void {
    const strip = plate(group, redTapeMat, x, 0.0028, z, w, d);
    strip.rotation.x = -Math.PI / 2;
    strip.name = `${name}_lab`;

    const isHoriz = w > d;
    const edge = plate(
      group,
      redLineEdgeMat,
      x,
      0.0031,
      z,
      isHoriz ? w : d * 0.28,
      isHoriz ? d * 0.28 : d
    );
    edge.rotation.x = -Math.PI / 2;
  }

  function addLabCaseDetails(
    parent: THREE.Object3D,
    width: number,
    depth: number,
    height: number
  ): THREE.Group {
    const g = new THREE.Group();
    g.name = 'lab_case_visual';
    parent.add(g);

    // Anodized dark rubberized base bumper
    box(g, darkFrame, 0, -height / 2 + 0.018, 0, width + 0.004, 0.036, depth + 0.004);
    // Clean white-silver instrument block
    const body = box(g, caseMat, 0, 0.01, 0, width - 0.008, height - 0.042, depth - 0.008);
    body.castShadow = castShadows;
    body.receiveShadow = true;
    // Top cap & corner bumper guards
    box(g, anodizedAlum, 0, height / 2 - 0.01, 0, width, 0.02, depth);
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        box(
          g,
          darkFrame,
          sx * (width / 2 - 0.014),
          0,
          sz * (depth / 2 - 0.014),
          0.026,
          height,
          0.026
        );
      }
    }
    return g;
  }

  function addLabPylonDetails(
    parent: THREE.Object3D,
    radius: number,
    height: number
  ): THREE.Group {
    const g = new THREE.Group();
    g.name = 'lab_pylon_visual';
    parent.add(g);

    // Main brushed lab cylinder shell
    const body = new THREE.Mesh(cyl, pylonBodyMat);
    body.scale.set(radius * 0.99, height - 0.02, radius * 0.99);
    body.castShadow = castShadows;
    body.receiveShadow = true;
    g.add(body);

    // Base & top anodized collars + high-visibility yellow calibration rings
    for (const [yFrac, h, mat] of [
      [-0.46, 0.024, darkFrame],
      [-0.24, 0.028, safetyYellow],
      [0.24, 0.028, safetyYellow],
      [0.47, 0.018, anodizedAlum],
    ] as const) {
      const ring = new THREE.Mesh(cyl, mat);
      ring.position.y = height * yFrac;
      ring.scale.set(radius * 1.02, h, radius * 1.02);
      g.add(ring);
    }
    return g;
  }

  return {
    group,
    floorMat,
    skirtMat,
    wallMat,
    addWall,
    addPerimeterSurround,
    addInnerAcrylicDivider,
    addRedBoundaryStrip,
    addLabCaseDetails,
    addLabPylonDetails,
    createStandBaseMat: () =>
      track(
        new THREE.MeshStandardMaterial({
          color: 0xfacc15,
          roughness: 0.36,
          metalness: 0.25,
        })
      ),
  };
}
