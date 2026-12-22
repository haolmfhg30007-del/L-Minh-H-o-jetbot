import * as THREE from 'three';

type Disposable = { dispose(): void };

function makeTex(
  w: number,
  h: number,
  fallback: [number, number, number],
  draw: (ctx: CanvasRenderingContext2D) => void
): THREE.Texture {
  const canvas = typeof document === 'undefined' ? null : document.createElement('canvas');
  let tex: THREE.Texture;
  if (canvas) {
    canvas.width = w;
    canvas.height = h;
    draw(canvas.getContext('2d')!);
    tex = new THREE.CanvasTexture(canvas);
  } else {
    tex = new THREE.DataTexture(new Uint8Array([...fallback, 255]), 1, 1);
  }
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export interface RoomThemeVisuals {
  group: THREE.Group;
  floorMat: THREE.MeshStandardMaterial;
  skirtMat: THREE.MeshStandardMaterial;
  wallMat: THREE.MeshStandardMaterial;
  standBaseMat: THREE.MeshStandardMaterial;
  addWall: (
    x: number,
    z: number,
    length: number,
    height: number,
    thickness: number,
    rotation: number,
    featured: boolean
  ) => void;
  addSurround: (roomSize: number, thickness: number) => void;
  addInnerDivider: (x: number, z: number, width: number, height: number, depth: number) => void;
  addRedStrip: (x: number, z: number, w: number, d: number, name: string) => void;
  addBoxObstacleVisual: (
    parent: THREE.Object3D,
    width: number,
    depth: number,
    height: number
  ) => THREE.Group;
  addCylinderObstacleVisual: (
    parent: THREE.Object3D,
    radius: number,
    height: number
  ) => THREE.Group;
}

/* ============================================================================
   CLASSROOM THEME ("Lớp học")
   Bright ceramic/terrazzo floor, cream walls + green chalkboard, student desks
   outside ±2.2 m perimeter, wooden supply crate & round classroom bin props.
   ============================================================================ */

export function createClassroomMazeVisuals(
  parentRoot: THREE.Group,
  disposables: Disposable[],
  anisotropy: number,
  castShadows: boolean
): RoomThemeVisuals {
  const track = <T extends Disposable>(v: T): T => {
    disposables.push(v);
    return v;
  };

  const group = new THREE.Group();
  group.name = 'apriltag_classroom_visuals';
  parentRoot.add(group);

  const floorTex = track(
    makeTex(1024, 1024, [232, 224, 206], (ctx) => {
      ctx.fillStyle = '#efe8d8';
      ctx.fillRect(0, 0, 1024, 1024);
      const step = 128; // 0.50 m per tile (8x8 in 4m x 4m)
      for (let z = 0; z < 8; z++) {
        for (let x = 0; x < 8; x++) {
          ctx.fillStyle = (x + z) % 2 === 0 ? '#f4efe3' : '#e9e0cc';
          ctx.fillRect(x * step + 1, z * step + 1, step - 2, step - 2);
          // Subtle terrazzo flecks
          ctx.fillStyle = 'rgba(120, 113, 108, 0.12)';
          for (let i = 0; i < 6; i++) {
            ctx.fillRect(
              x * step + ((i * 37 + x * 19) % 108) + 8,
              z * step + ((i * 53 + z * 23) % 108) + 8,
              3,
              3
            );
          }
        }
      }
      ctx.strokeStyle = 'rgba(120, 106, 82, 0.28)';
      ctx.lineWidth = 2;
      for (let i = 0; i <= 8; i++) {
        const p = i * step;
        ctx.beginPath();
        ctx.moveTo(p, 0);
        ctx.lineTo(p, 1024);
        ctx.moveTo(0, p);
        ctx.lineTo(1024, p);
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(68, 64, 60, 0.5)';
      ctx.font = 'bold 20px monospace';
      ctx.textAlign = 'center';
      ctx.fillText('LỚP HỌC THỰC HÀNH · 4.00 m × 4.00 m (1:1)', 512, 996);
    })
  );
  floorTex.anisotropy = anisotropy;

  const wallPanelTex = track(
    makeTex(1024, 192, [245, 240, 224], (ctx) => {
      // Cream upper wall
      ctx.fillStyle = '#faf5e8';
      ctx.fillRect(0, 0, 1024, 116);
      // Warm sage-yellow classroom dado wainscot
      ctx.fillStyle = '#e7ddc3';
      ctx.fillRect(0, 116, 1024, 76);
      // Wood trim rail
      ctx.fillStyle = '#9a6b3e';
      ctx.fillRect(0, 112, 1024, 8);
      // Subtle ruler ticks along baseboard
      ctx.fillStyle = '#eab308';
      ctx.fillRect(0, 174, 1024, 4);
      for (let x = 0; x < 1024; x += 64) {
        ctx.fillStyle = 'rgba(92, 64, 36, 0.16)';
        ctx.fillRect(x, 120, 2, 54);
      }
      ctx.fillStyle = 'rgba(68, 64, 60, 0.48)';
      ctx.font = 'bold 16px sans-serif';
      ctx.fillText('KHU THỰC HÀNH ROBOT · LỚP HỌC', 28, 94);
    })
  );
  wallPanelTex.anisotropy = anisotropy;

  const chalkboardTex = track(
    makeTex(512, 192, [29, 77, 54], (ctx) => {
      ctx.fillStyle = '#1f4e3d';
      ctx.fillRect(0, 0, 512, 192);
      ctx.strokeStyle = 'rgba(255,255,255,0.12)';
      ctx.lineWidth = 1;
      for (let y = 36; y < 180; y += 28) {
        ctx.beginPath();
        ctx.moveTo(16, y);
        ctx.lineTo(496, y);
        ctx.stroke();
      }
      ctx.fillStyle = '#fef9c3';
      ctx.font = 'bold 20px sans-serif';
      ctx.fillText('JETBOT APRILTAG LAB', 28, 42);
      ctx.fillStyle = 'rgba(255,255,255,0.88)';
      ctx.font = '15px monospace';
      ctx.fillText('Tag 0→1→2→3 · z = 0.80m ± 0.10m', 28, 86);
      ctx.fillText('LIDAR: 0.40m · Stop ≤ 0.50m', 28, 122);
      ctx.fillText('Quét 0.06 · Tiến 0.20 (T3: 0.15)', 28, 158);
    })
  );

  const floorMat = track(
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.58, metalness: 0.04 })
  );
  const skirtMat = track(
    new THREE.MeshStandardMaterial({ color: 0xd8cbb2, roughness: 0.78, metalness: 0.02 })
  );
  const wallMat = track(
    new THREE.MeshStandardMaterial({ color: 0xf4ede0, roughness: 0.72, metalness: 0.02 })
  );
  const panelMat = track(
    new THREE.MeshStandardMaterial({ map: wallPanelTex, roughness: 0.68, metalness: 0.02 })
  );
  const oakMat = track(
    new THREE.MeshStandardMaterial({ color: 0xb9854c, roughness: 0.68, metalness: 0.04 })
  );
  const darkWoodMat = track(
    new THREE.MeshStandardMaterial({ color: 0x7c532d, roughness: 0.74, metalness: 0.04 })
  );
  const metalLegMat = track(
    new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.45, metalness: 0.6 })
  );
  const chalkMat = track(
    new THREE.MeshStandardMaterial({ map: chalkboardTex, roughness: 0.86, metalness: 0.02 })
  );
  const bookCrateMat = track(
    new THREE.MeshStandardMaterial({ color: 0xd4a36a, roughness: 0.72, metalness: 0.04 })
  );
  const binMat = track(
    new THREE.MeshStandardMaterial({ color: 0x4f6d7a, roughness: 0.54, metalness: 0.18 })
  );
  const yellowAccent = track(
    new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.38, metalness: 0.15 })
  );
  const standBaseMat = track(
    new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.4, metalness: 0.22 })
  );
  const redTapeMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xe11d48,
      emissive: 0x9f1239,
      emissiveIntensity: 0.3,
      roughness: 0.42,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    })
  );

  const cube = track(new THREE.BoxGeometry(1, 1, 1));
  const plane = track(new THREE.PlaneGeometry(1, 1));
  const cyl = track(new THREE.CylinderGeometry(1, 1, 1, 24));

  const box = (
    parent: THREE.Object3D,
    mat: THREE.Material,
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number
  ) => {
    const m = new THREE.Mesh(cube, mat);
    m.position.set(x, y, z);
    m.scale.set(w, h, d);
    parent.add(m);
    return m;
  };
  const plate = (
    parent: THREE.Object3D,
    mat: THREE.Material,
    x: number,
    y: number,
    z: number,
    w: number,
    h: number
  ) => {
    const m = new THREE.Mesh(plane, mat);
    m.position.set(x, y, z);
    m.scale.set(w, h, 1);
    parent.add(m);
    return m;
  };

  function addDesk(px: number, pz: number, rotY = 0): void {
    const desk = new THREE.Group();
    desk.position.set(px, 0, pz);
    desk.rotation.y = rotY;
    group.add(desk);
    const top = box(desk, oakMat, 0, 0.72, 0, 1.15, 0.045, 0.56);
    top.castShadow = castShadows;
    top.receiveShadow = true;
    for (const lx of [-0.5, 0.5]) {
      for (const lz of [-0.22, 0.22]) {
        box(desk, metalLegMat, lx, 0.36, lz, 0.04, 0.72, 0.04);
      }
    }
    // Simple chair tucked in front
    box(desk, oakMat, 0, 0.44, 0.42, 0.42, 0.035, 0.4);
    box(desk, oakMat, 0, 0.66, 0.6, 0.42, 0.32, 0.035);
    for (const cx of [-0.18, 0.18]) {
      for (const cz of [0.25, 0.59]) {
        box(desk, metalLegMat, cx, 0.22, cz, 0.03, 0.44, 0.03);
      }
    }
  }

  return {
    group,
    floorMat,
    skirtMat,
    wallMat,
    standBaseMat,
    addWall: (x, z, length, height, thickness, rotation, featured) => {
      const wall = new THREE.Group();
      wall.position.set(x, 0, z);
      wall.rotation.y = rotation;
      group.add(wall);
      const front = thickness / 2;
      plate(wall, panelMat, 0, height / 2, front + 0.001, length, height - 0.02).receiveShadow = true;
      box(wall, oakMat, 0, height - 0.015, 0, length, 0.032, thickness + 0.018);
      box(wall, darkWoodMat, 0, 0.025, front + 0.002, length, 0.05, 0.01);
      for (const frac of [-0.48, -0.16, 0.16, 0.48]) {
        box(wall, oakMat, frac * length, height / 2, front + 0.006, 0.045, height, 0.02);
      }
      if (featured) {
        // Framed classroom chalkboard mounted cleanly above the wall rim
        box(wall, darkWoodMat, 0, height + 0.48, -0.02, 2.15, 0.88, 0.06);
        plate(wall, chalkMat, 0, height + 0.48, 0.015, 2.02, 0.76);
        box(wall, oakMat, 0, height + 0.06, 0.04, 1.9, 0.03, 0.09);
      }
    },
    addSurround: (roomSize, thickness) => {
      const outer = roomSize / 2 + thickness;
      // Outer student desks strictly outside ±2.3 m
      addDesk(-1.35, outer + 0.65, 0);
      addDesk(1.35, outer + 0.65, 0);
      addDesk(-outer - 0.68, 0.85, Math.PI / 2);
      addDesk(outer + 0.68, -0.85, -Math.PI / 2);

      // Wooden bookshelf outside +X wall
      const shelf = new THREE.Group();
      shelf.position.set(outer + 0.56, 0, 1.15);
      group.add(shelf);
      box(shelf, darkWoodMat, 0, 0.68, 0, 0.36, 1.36, 1.05).castShadow = castShadows;
      for (const [sy, color] of [
        [0.32, 0x2563eb],
        [0.64, 0xeab308],
        [0.96, 0xdc2626],
      ] as const) {
        const bMat = track(new THREE.MeshStandardMaterial({ color, roughness: 0.75 }));
        box(shelf, bMat, -0.1, sy, -0.24, 0.2, 0.22, 0.34);
        box(shelf, oakMat, -0.1, sy - 0.02, 0.18, 0.2, 0.18, 0.26);
      }

      // Corner yellow school-zone markers
      const pHalf = outer + 0.16;
      const pLen = pHalf * 2 + 0.03;
      for (const [x, z, w, d] of [
        [0, pHalf, pLen, 0.028],
        [0, -pHalf, pLen, 0.028],
        [pHalf, 0, 0.028, pLen],
        [-pHalf, 0, 0.028, pLen],
      ] as const) {
        box(group, yellowAccent, x, 0.001, z, w, 0.002, d);
      }
    },
    addInnerDivider: (x, z, width, height, depth) => {
      const div = new THREE.Group();
      div.position.set(x, 0, z);
      group.add(div);
      // Low wooden classroom partition desk divider
      box(div, darkWoodMat, 0, 0.03, 0, width, 0.06, depth);
      box(div, oakMat, 0, height / 2, 0, width - 0.04, height - 0.04, depth * 0.78).castShadow =
        castShadows;
      box(div, yellowAccent, 0, height - 0.014, 0, width, 0.028, depth);
      for (const px of [-width / 2 + 0.025, width / 2 - 0.025]) {
        box(div, metalLegMat, px, height / 2, 0, 0.04, height, depth + 0.008);
      }
    },
    addRedStrip: (x, z, w, d, name) => {
      const m = plate(group, redTapeMat, x, 0.0028, z, w, d);
      m.rotation.x = -Math.PI / 2;
      m.name = `${name}_classroom`;
    },
    addBoxObstacleVisual: (parent, width, depth, height) => {
      const g = new THREE.Group();
      g.name = 'classroom_crate_visual';
      parent.add(g);
      // Wooden classroom storage bin with books/supplies rim
      box(g, darkWoodMat, 0, -height / 2 + 0.02, 0, width, 0.04, depth);
      const body = box(g, bookCrateMat, 0, 0.01, 0, width - 0.006, height - 0.04, depth - 0.006);
      body.castShadow = castShadows;
      body.receiveShadow = true;
      box(g, yellowAccent, 0, height * 0.14, 0, width + 0.002, 0.04, depth + 0.002);
      box(g, darkWoodMat, 0, height / 2 - 0.015, 0, width, 0.03, depth);
      return g;
    },
    addCylinderObstacleVisual: (parent, radius, height) => {
      const g = new THREE.Group();
      g.name = 'classroom_bin_visual';
      parent.add(g);
      const body = new THREE.Mesh(cyl, binMat);
      body.scale.set(radius * 0.98, height - 0.02, radius * 0.98);
      body.castShadow = castShadows;
      body.receiveShadow = true;
      g.add(body);
      const rim = new THREE.Mesh(cyl, yellowAccent);
      rim.position.y = height * 0.45;
      rim.scale.set(radius * 1.03, 0.03, radius * 1.03);
      g.add(rim);
      const base = new THREE.Mesh(cyl, darkWoodMat);
      base.position.y = -height * 0.46;
      base.scale.set(radius * 1.02, 0.026, radius * 1.02);
      g.add(base);
      return g;
    },
  };
}

/* ============================================================================
   BEDROOM THEME ("Phòng ngủ")
   Warm oak hardwood floor, cozy ivory walls, exterior bed/nightstand/wardrobe
   strictly outside ±2.2 m, woven ottoman cube & round hamper obstacle props.
   ============================================================================ */

export function createBedroomMazeVisuals(
  parentRoot: THREE.Group,
  disposables: Disposable[],
  anisotropy: number,
  castShadows: boolean
): RoomThemeVisuals {
  const track = <T extends Disposable>(v: T): T => {
    disposables.push(v);
    return v;
  };

  const group = new THREE.Group();
  group.name = 'apriltag_bedroom_visuals';
  parentRoot.add(group);

  const floorTex = track(
    makeTex(1024, 1024, [196, 158, 118], (ctx) => {
      ctx.fillStyle = '#d3b289';
      ctx.fillRect(0, 0, 1024, 1024);
      // Hardwood planks with alternating subtle warmth
      const plankH = 64;
      for (let row = 0; row < 16; row++) {
        const y = row * plankH;
        ctx.fillStyle = row % 2 === 0 ? '#dab990' : '#cfa97e';
        ctx.fillRect(0, y, 1024, plankH - 2);
        // Subtle grain line
        ctx.fillStyle = 'rgba(120, 82, 46, 0.12)';
        ctx.fillRect(0, y + 18, 1024, 2);
        ctx.fillRect(0, y + 40, 1024, 1);
        // Vertical plank joints
        const offset = (row % 3) * 180;
        for (let x = offset; x < 1024; x += 340) {
          ctx.fillStyle = 'rgba(102, 69, 38, 0.25)';
          ctx.fillRect(x, y, 2, plankH);
        }
      }
      // Subtle 0.50 m measurement grid so scale 1:1 remains unmistakable
      ctx.strokeStyle = 'rgba(71, 55, 36, 0.22)';
      ctx.lineWidth = 2;
      for (let i = 0; i <= 8; i++) {
        const p = i * 128;
        ctx.beginPath();
        ctx.moveTo(p, 0);
        ctx.lineTo(p, 1024);
        ctx.moveTo(0, p);
        ctx.lineTo(1024, p);
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(56, 42, 28, 0.58)';
      ctx.font = 'bold 20px monospace';
      ctx.textAlign = 'center';
      ctx.fillText('PHÒNG NGỦ · 4.00 m × 4.00 m (1:1)', 512, 996);
    })
  );
  floorTex.anisotropy = anisotropy;

  const wallTex = track(
    makeTex(1024, 192, [247, 243, 236], (ctx) => {
      const grad = ctx.createLinearGradient(0, 0, 0, 192);
      grad.addColorStop(0, '#fcfaf6');
      grad.addColorStop(1, '#ede5d7');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 1024, 192);
      // Soft vertical wallpaper stripe
      for (let x = 0; x < 1024; x += 48) {
        ctx.fillStyle = 'rgba(202, 138, 4, 0.045)';
        ctx.fillRect(x, 0, 20, 192);
      }
      // Clean white baseboard
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 162, 1024, 30);
      ctx.fillStyle = '#eab308';
      ctx.fillRect(0, 160, 1024, 3);
    })
  );
  wallTex.anisotropy = anisotropy;

  const artTex = track(
    makeTex(256, 160, [250, 204, 21], (ctx) => {
      ctx.fillStyle = '#fefce8';
      ctx.fillRect(0, 0, 256, 160);
      ctx.fillStyle = '#eab308';
      ctx.beginPath();
      ctx.arc(88, 68, 36, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#334155';
      ctx.beginPath();
      ctx.moveTo(0, 160);
      ctx.lineTo(118, 72);
      ctx.lineTo(256, 160);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#64748b';
      ctx.beginPath();
      ctx.moveTo(100, 160);
      ctx.lineTo(192, 92);
      ctx.lineTo(256, 160);
      ctx.closePath();
      ctx.fill();
    })
  );

  const floorMat = track(
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.62, metalness: 0.03 })
  );
  const skirtMat = track(
    new THREE.MeshStandardMaterial({ color: 0xe6dac7, roughness: 0.8, metalness: 0.02 })
  );
  const wallMat = track(
    new THREE.MeshStandardMaterial({ map: wallTex, roughness: 0.78, metalness: 0.02 })
  );
  const creamTrim = track(
    new THREE.MeshStandardMaterial({ color: 0xf8f5ef, roughness: 0.65, metalness: 0.02 })
  );
  const walnutMat = track(
    new THREE.MeshStandardMaterial({ color: 0x6f4e37, roughness: 0.72, metalness: 0.04 })
  );
  const linenMat = track(
    new THREE.MeshStandardMaterial({ color: 0xfefce8, roughness: 0.88, metalness: 0.0 })
  );
  const blanketMat = track(
    new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.82, metalness: 0.02 })
  );
  const ottomanMat = track(
    new THREE.MeshStandardMaterial({ color: 0x9ca3af, roughness: 0.86, metalness: 0.02 })
  );
  const hamperMat = track(
    new THREE.MeshStandardMaterial({ color: 0xc29e74, roughness: 0.85, metalness: 0.02 })
  );
  const artMat = track(new THREE.MeshStandardMaterial({ map: artTex, roughness: 0.7 }));
  const standBaseMat = track(
    new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.4, metalness: 0.18 })
  );
  const redTapeMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xe11d48,
      emissive: 0x9f1239,
      emissiveIntensity: 0.3,
      roughness: 0.42,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    })
  );

  const cube = track(new THREE.BoxGeometry(1, 1, 1));
  const plane = track(new THREE.PlaneGeometry(1, 1));
  const cyl = track(new THREE.CylinderGeometry(1, 1, 1, 24));

  const box = (
    parent: THREE.Object3D,
    mat: THREE.Material,
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number
  ) => {
    const m = new THREE.Mesh(cube, mat);
    m.position.set(x, y, z);
    m.scale.set(w, h, d);
    parent.add(m);
    return m;
  };
  const plate = (
    parent: THREE.Object3D,
    mat: THREE.Material,
    x: number,
    y: number,
    z: number,
    w: number,
    h: number
  ) => {
    const m = new THREE.Mesh(plane, mat);
    m.position.set(x, y, z);
    m.scale.set(w, h, 1);
    parent.add(m);
    return m;
  };

  return {
    group,
    floorMat,
    skirtMat,
    wallMat,
    standBaseMat,
    addWall: (x, z, length, height, thickness, rotation, featured) => {
      const wall = new THREE.Group();
      wall.position.set(x, 0, z);
      wall.rotation.y = rotation;
      group.add(wall);
      const front = thickness / 2;
      plate(wall, wallMat, 0, height / 2, front + 0.001, length, height - 0.02).receiveShadow = true;
      box(wall, creamTrim, 0, height - 0.015, 0, length, 0.03, thickness + 0.018);
      box(wall, walnutMat, 0, 0.025, front + 0.002, length, 0.05, 0.01);
      if (featured) {
        // Cozy framed minimal art print above bedroom perimeter wall
        box(wall, walnutMat, 0, height + 0.45, -0.02, 1.32, 0.84, 0.05);
        plate(wall, artMat, 0, height + 0.45, 0.012, 1.2, 0.72);
      }
    },
    addSurround: (roomSize, thickness) => {
      const outer = roomSize / 2 + thickness;

      // Exterior bed placed behind +Z wall (never blocks 4x4m test room)
      const bed = new THREE.Group();
      bed.position.set(-0.5, 0, outer + 1.0);
      group.add(bed);
      box(bed, walnutMat, 0, 0.2, 0, 1.65, 0.26, 1.48).castShadow = castShadows;
      box(bed, walnutMat, 0, 0.56, 0.72, 1.65, 0.85, 0.08);
      box(bed, linenMat, 0, 0.4, -0.04, 1.54, 0.22, 1.34);
      box(bed, blanketMat, 0, 0.44, -0.34, 1.56, 0.2, 0.72);
      for (const px of [-0.42, 0.42]) {
        box(bed, creamTrim, px, 0.54, 0.46, 0.54, 0.14, 0.34);
      }

      // Exterior nightstand with warm lamp beside the bed
      const stand = new THREE.Group();
      stand.position.set(0.88, 0, outer + 0.72);
      group.add(stand);
      box(stand, walnutMat, 0, 0.28, 0, 0.52, 0.56, 0.46).castShadow = castShadows;
      const lampShade = new THREE.Mesh(cyl, blanketMat);
      lampShade.position.set(0, 0.78, 0);
      lampShade.scale.set(0.14, 0.22, 0.14);
      stand.add(lampShade);
      const lampStem = new THREE.Mesh(cyl, creamTrim);
      lampStem.position.set(0, 0.62, 0);
      lampStem.scale.set(0.03, 0.14, 0.03);
      stand.add(lampStem);

      // Exterior wardrobe outside -X wall
      const wardrobe = new THREE.Group();
      wardrobe.position.set(-outer - 0.52, 0, 0.8);
      group.add(wardrobe);
      box(wardrobe, creamTrim, 0, 0.78, 0, 0.54, 1.56, 1.28).castShadow = castShadows;
      box(wardrobe, walnutMat, 0.275, 0.78, 0, 0.015, 1.48, 0.02);
      box(wardrobe, blanketMat, 0.285, 0.78, -0.09, 0.02, 0.18, 0.02);
      box(wardrobe, blanketMat, 0.285, 0.78, 0.09, 0.02, 0.18, 0.02);

      // Exterior soft woven rug border framing the 4x4m play mat
      const pHalf = outer + 0.24;
      const pLen = pHalf * 2 + 0.04;
      for (const [x, z, w, d] of [
        [0, pHalf, pLen, 0.035],
        [0, -pHalf, pLen, 0.035],
        [pHalf, 0, 0.035, pLen],
        [-pHalf, 0, 0.035, pLen],
      ] as const) {
        box(group, blanketMat, x, 0.001, z, w, 0.002, d);
      }
    },
    addInnerDivider: (x, z, width, height, depth) => {
      const div = new THREE.Group();
      div.position.set(x, 0, z);
      group.add(div);
      // Low white-and-walnut bedroom storage bench divider
      box(div, walnutMat, 0, 0.035, 0, width, 0.07, depth);
      box(div, creamTrim, 0, height / 2, 0, width - 0.03, height - 0.05, depth * 0.85).castShadow =
        castShadows;
      box(div, blanketMat, 0, height - 0.02, 0, width, 0.04, depth * 0.96);
    },
    addRedStrip: (x, z, w, d, name) => {
      const m = plate(group, redTapeMat, x, 0.0028, z, w, d);
      m.rotation.x = -Math.PI / 2;
      m.name = `${name}_bedroom`;
    },
    addBoxObstacleVisual: (parent, width, depth, height) => {
      const g = new THREE.Group();
      g.name = 'bedroom_ottoman_visual';
      parent.add(g);
      // Cozy upholstered fabric storage cube ottoman
      const body = box(g, ottomanMat, 0, -0.015, 0, width - 0.004, height - 0.05, depth - 0.004);
      body.castShadow = castShadows;
      body.receiveShadow = true;
      box(g, blanketMat, 0, height / 2 - 0.03, 0, width + 0.004, 0.06, depth + 0.004);
      box(g, walnutMat, 0, -height / 2 + 0.015, 0, width * 0.9, 0.03, depth * 0.9);
      return g;
    },
    addCylinderObstacleVisual: (parent, radius, height) => {
      const g = new THREE.Group();
      g.name = 'bedroom_hamper_visual';
      parent.add(g);
      // Woven round laundry hamper basket
      const body = new THREE.Mesh(cyl, hamperMat);
      body.scale.set(radius * 0.98, height - 0.02, radius * 0.98);
      body.castShadow = castShadows;
      body.receiveShadow = true;
      g.add(body);
      const lid = new THREE.Mesh(cyl, creamTrim);
      lid.position.y = height * 0.45;
      lid.scale.set(radius * 1.03, 0.035, radius * 1.03);
      g.add(lid);
      const band = new THREE.Mesh(cyl, blanketMat);
      band.position.y = 0;
      band.scale.set(radius * 1.01, 0.032, radius * 1.01);
      g.add(band);
      return g;
    },
  };
}
