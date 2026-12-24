import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import * as xb from 'xrblocks';

import { buildJetBotModel, type JetBotModelHandles } from './jetbotModel';
import {
  ARENA_WALL_CENTER,
  ARENA_WALL_THICKNESS,
  ArenaAutopilot,
  stepDifferentialDrive,
  computeExplodedOffsets,
  computeAssemblyStepState,
  computeTelemetry,
  type RobotPose,
  type ObstacleBox,
  type DriveInput,
} from './kinematics';
import {
  JETBOT_HOTSPOTS,
  ASSEMBLY_STEPS,
  REAL_PHOTO_GALLERY,
  type HotspotSpec,
} from './data';
import { gsap } from './gsapCompat';
import {
  buildAprilTagMazeScene,
  MAZE_START_POSE,
  ROOM_HALF_M,
  type AprilTagMazeSceneHandles,
  type AprilTagBoard,
  type MazeObstacle,
  type MazeTheme,
} from './apriltagMazeScene';
import {
  AprilTagNavigator,
  CAMERA_INTRINSICS,
  stepMazePose,
} from './apriltagNavigator';
import {
  BotCodeExecutor,
  parseBotCode,
  CODE_PRESET_SQUARE,
  CODE_PRESET_TRIANGLE,
  CODE_PRESET_STAR,
  CODE_PRESET_HAND_GESTURE,
} from './botCodeDrawer';
import {
  buildWarehouseArena,
  type WarehouseArenaHandles,
  type WarehouseObstacleKind,
} from './warehouseArena';
import {
  HandGestureCameraService,
  GestureDebouncer,
  HAND_GESTURE_META,
  HAND_DEBOUNCE_MS,
  HAND_LOST_STOP_MS,
  classifyHandGesture,
  buildSimulatedHandLandmarks,
  drawHandOverlay,
  type HandGestureCommand,
  type ControlSourcePriority,
  type HandGesturePayload,
  type HandGestureOverride,
  type HandLandmark,
} from './handGestureController';

type AppMode = 'showroom' | 'assembly' | 'simulator' | 'apriltag' | 'hand';
type SimCameraPreset = 'cam1' | 'cam2' | 'cam3' | 'cam4' | 'quad';

/**
 * Easy-to-tune visual parameters for Mode 3 Industrial Warehouse LiDAR volumetric sweep,
 * surface scan contours, and hit point cloud.
 */
const LIDAR_VISUAL_CONFIG = {
  sweepFanOpacity: 0.28,
  sweepTrailingRad: 1.35,
  rayAmbientOpacity: 0.035,
  raySweepOpacity: 0.78,
  contourOpacity: 0.72,
  hitDotSize: 0.22,
  hitDotBrightness: 1.05,
  scanPlaneY: 0.72,
};

function createLidarDotTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  grad.addColorStop(0, 'rgba(255, 225, 225, 1.0)');
  grad.addColorStop(0.28, 'rgba(255, 50, 56, 0.95)');
  grad.addColorStop(0.65, 'rgba(255, 24, 34, 0.35)');
  grad.addColorStop(1, 'rgba(255, 20, 30, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(canvas);
}

// Detect software WebGL (SwiftShader / llvmpipe) per threejs skill
const isSoftwareGl = (() => {
  try {
    const probeCanvas = document.createElement('canvas');
    const gl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
})();

// Pre-allocated scratch math objects (Zero GC in render loop)
const _projVec = new THREE.Vector3();
const _lidarOriginWorld = new THREE.Vector3();
const _rayDir = new THREE.Vector3();
const _fpvWorldPos = new THREE.Vector3();
const _fpvWorldQuat = new THREE.Quaternion();
const _fpvLookDir = new THREE.Vector3();

/**
 * XR Blocks Script class wrapping the JetBot 3D Digital Twin & ROS SLAM Simulator.
 */
export class JetBotStudioScript extends xb.Script {
  public jetbotHandles?: JetBotModelHandles;

  init(): void {
    this.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.4));
  }
}

class JetBotWebApp {
  private mode: AppMode = 'showroom';
  private scene!: THREE.Scene;
  private camera!: THREE.PerspectiveCamera;
  private fpvCamera!: THREE.PerspectiveCamera;
  private renderer!: THREE.WebGLRenderer;
  private fpvRenderer?: THREE.WebGLRenderer;
  private controls!: OrbitControls;

  private jetbot!: JetBotModelHandles;
  private contactShadow!: THREE.Mesh;

  // Scene Lights (Reconfigured dynamically between Dark Studio and Industrial Warehouse)
  private hemiLight!: THREE.HemisphereLight;
  private keyLight!: THREE.DirectionalLight;
  private fillLight!: THREE.DirectionalLight;
  private rimLight!: THREE.DirectionalLight;

  // Arena, Industrial Warehouse & Lidar Raycasting
  private arenaGroup!: THREE.Group;
  private studioFloorGroup!: THREE.Group;
  private warehouseArena!: WarehouseArenaHandles;
  private obstacleMeshes: THREE.Object3D[] = [];
  private obstacles: ObstacleBox[] = [];
  private obstacleSpawnCounter = 0;
  private selectedSpawnKind: WarehouseObstacleKind | 'random' = 'random';
  private simObstacleMeta = new Map<string, { kind: WarehouseObstacleKind; customColor?: number }>();
  private customObsColor: number | undefined = undefined;
  private guideFlagsGroup!: THREE.Group;
  private guideFlagsVisible = true;
  private lidarFanMesh!: THREE.Mesh;
  private lidarLinesMesh!: THREE.LineSegments;
  private lidarContourMesh!: THREE.LineSegments;
  private lidarPointsMesh!: THREE.Points;
  private readonly scanRay = new THREE.Ray();
  private readonly scanHit = new THREE.Vector3();
  private readonly scanBounds = new Map<THREE.Object3D, THREE.Box3>();
  private lastRadarUpdate = -Infinity;
  private lidarRaysCount = 180;
  private lidarDistances: Float32Array;
  private lidarHitX: Float32Array;
  private lidarHitZ: Float32Array;
  private lidarIsHit: Uint8Array;
  private lidarPulse: Float32Array;

  // Mode 3 Multi-Camera Rig (CAM 1-4 & Optional 4-Up Quad View) & Obstacle Drag-and-Drop
  private simCameraPreset: SimCameraPreset = 'cam1';
  private quadCameras: THREE.PerspectiveCamera[] = [];
  private simObstacleHighlight!: THREE.Group;
  private simHighlightBorderMat!: THREE.LineBasicMaterial;
  private simHighlightFillMat!: THREE.MeshBasicMaterial;
  private hoveredSimObstacle: { obs: ObstacleBox; mesh: THREE.Object3D } | null = null;
  private selectedSimObstacle: { obs: ObstacleBox; mesh: THREE.Object3D } | null = null;
  private activeSimDrag: {
    obs: ObstacleBox;
    mesh: THREE.Object3D;
    offsetX: number;
    offsetZ: number;
    quadCamIndex: number | null;
  } | null = null;

  // Showroom hover highlight state (replaces numbered 1..8 pins)
  private hoveredHotspotId: number | null = null;
  private hoveredPartSavedEmissives = new Map<
    THREE.MeshStandardMaterial,
    { color: number; intensity: number }
  >();
  private clonedHoverMeshes = new WeakSet<THREE.Mesh>();

  // Assembly auto-play timer
  private autoAssemblyTimer: number | null = null;

  // Application State
  private activeAssemblyStep = 7;
  private explodedFactor = 0;
  private targetExplodedFactor = 0;
  private autoRotate = false;
  private lidarTierVisible = true;
  private lidarScanEnabled = true;
  private autopilotEnabled = false;
  private readonly arenaAutopilot = new ArenaAutopilot();
  private powerOn = true;

  private pose: RobotPose = {
    x: 0,
    z: 0,
    heading: 0,
    leftWheelAngle: 0,
    rightWheelAngle: 0,
    casterSwivelAngle: 0,
    casterRollAngle: 0,
    leftRpm: 0,
    rightRpm: 0,
    linearVelocity: 0,
    angularVelocity: 0,
  };

  private heldKeys = new Set<string>();
  private virtualDrive: DriveInput = { throttle: 0, steering: 0, speedMultiplier: 1.0 };
  private clock = new THREE.Clock();
  private elapsedTotal = 0;
  private frameCounter = 0;

  private hotspotPinEls = new Map<number, HTMLButtonElement>();
  private explorerTab: 'parts' | 'photos' = 'parts';
  private activeRealPhotoIndex = 0;

  // Mode 05: AprilTag Maze, Perception, Drag-and-Drop & Shared Code-to-Trajectory Drawer
  private mazeScene!: AprilTagMazeSceneHandles;
  private mazeNavigator = new AprilTagNavigator();
  private codeExecutor = new BotCodeExecutor();
  private apriltagFpvCamera!: THREE.PerspectiveCamera;
  private apriltagFpvRenderer?: THREE.WebGLRenderer;
  private fullHudHidden = false;
  private dragPointerNdc = new THREE.Vector2();
  private dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  private dragIntersect = new THREE.Vector3();
  private dragRaycaster = new THREE.Raycaster();
  private activeDragTarget:
    | { kind: 'apriltag'; board: AprilTagBoard }
    | { kind: 'obstacle'; obstacle: MazeObstacle }
    | null = null;
  private selectedTagBoard: AprilTagBoard | null = null;
  private showroomPointerDown: { x: number; y: number; active: boolean } = {
    x: 0,
    y: 0,
    active: false,
  };

  // Mode 5: Camera Hand Gesture Control
  private readonly handService = new HandGestureCameraService();
  private readonly handDebouncer = new GestureDebouncer(HAND_DEBOUNCE_MS);
  private handSkeletonVisible = true;
  private handSimulatedGesture: HandGestureCommand = 'STOP';
  private handCurrentPayload: HandGesturePayload = {
    command: 'STOP',
    rawCommand: 'STOP',
    confidence: 0,
    linearV: 0,
    angularOmega: 0,
    leftWheelNorm: 0,
    rightWheelNorm: 0,
    throttle: 0,
    steering: 0,
    indexAngleDeg: 0,
    source: 'simulated',
    timestamp: 0,
  };
  private handLastLandmarks: HandLandmark[] | null = null;
  private handLastSeenMs = 0;
  private handSafetyBlockedReason: string | null = null;
  private handCameraStarting = false;
  private handCommandLog: Array<{
    time: string;
    cmd: HandGestureCommand;
    l: number;
    r: number;
    src: string;
  }> = [];
  private controlPriority: ControlSourcePriority = 'hand';
  private handOverrideHook:
    | ((payload: HandGesturePayload) => HandGestureOverride | void)
    | null = null;
  private handEstopLatched = false;
  private handSimLastFrameTs = 0;
  private handSimFps = 0;
  private handLastLoggedCmd: HandGestureCommand | null = null;
  private handLastUiSyncTs = 0;

  constructor() {
    this.lidarDistances = new Float32Array(this.lidarRaysCount).fill(8.0);
    this.lidarHitX = new Float32Array(this.lidarRaysCount);
    this.lidarHitZ = new Float32Array(this.lidarRaysCount);
    this.lidarIsHit = new Uint8Array(this.lidarRaysCount);
    this.lidarPulse = new Float32Array(this.lidarRaysCount);
    this.initThreeScene();
    this.buildArenaAndLidarVisuals();
    this.initAprilTagMazeAndCodeDrawer();
    this.initUI();
    this.exposeDebugHook();
    this.startRenderLoop();
  }

  private initThreeScene(): void {
    const container = document.getElementById('canvas-container')!;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xf2f4f7);
    this.scene.fog = new THREE.FogExp2(0xf2f4f7, 0.03);

    this.camera = new THREE.PerspectiveCamera(
      42,
      window.innerWidth / window.innerHeight,
      0.05,
      120
    );
    this.camera.position.set(-2.35, 1.85, 2.55);

    this.fpvCamera = new THREE.PerspectiveCamera(82, 480 / 300, 0.05, 55);
    const vfovDeg =
      (2 * Math.atan(CAMERA_INTRINSICS.height / (2 * CAMERA_INTRINSICS.fy)) * 180) /
      Math.PI;
    this.apriltagFpvCamera = new THREE.PerspectiveCamera(
      vfovDeg,
      CAMERA_INTRINSICS.width / CAMERA_INTRINSICS.height,
      0.02,
      16
    );

    this.renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    this.renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.shadowMap.enabled = !isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(this.renderer.domElement);

    // Studio Environment Reflection (RoomEnvironment + PMREMGenerator)
    const pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmremGenerator.fromScene(
      new RoomEnvironment(),
      0.04
    ).texture;
    pmremGenerator.dispose();

    // 3-Point Studio / Industrial Warehouse Lighting Rig
    this.hemiLight = new THREE.HemisphereLight(0xe0f2fe, 0x111827, 1.35);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(0xfffbeb, 2.4);
    this.keyLight.position.set(4.5, 7.5, 5.0);
    this.keyLight.castShadow = !isSoftwareGl;
    this.keyLight.shadow.mapSize.set(isSoftwareGl ? 1024 : 2048, isSoftwareGl ? 1024 : 2048);
    this.keyLight.shadow.camera.near = 0.5;
    this.keyLight.shadow.camera.far = 25;
    const d = 6;
    this.keyLight.shadow.camera.left = -d;
    this.keyLight.shadow.camera.right = d;
    this.keyLight.shadow.camera.top = d;
    this.keyLight.shadow.camera.bottom = -d;
    this.keyLight.shadow.bias = -0.0005;
    this.keyLight.shadow.normalBias = 0.025;
    this.scene.add(this.keyLight);

    this.fillLight = new THREE.DirectionalLight(0x93c5fd, 1.1);
    this.fillLight.position.set(-5.0, 3.5, -3.5);
    this.scene.add(this.fillLight);

    this.rimLight = new THREE.DirectionalLight(0x76b900, 0.95);
    this.rimLight.position.set(0, 4.0, -5.5);
    this.scene.add(this.rimLight);

    // 4 Auxiliary Cameras for Mode 3 Quad Split-Screen View (CAM 1-4)
    const aspect = window.innerWidth / window.innerHeight;
    this.quadCameras = [
      new THREE.PerspectiveCamera(42, aspect, 0.1, 140),
      new THREE.PerspectiveCamera(44, aspect, 0.1, 140),
      new THREE.PerspectiveCamera(40, aspect, 0.1, 140),
      new THREE.PerspectiveCamera(48, aspect, 0.1, 140),
    ];

    // OrbitControls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = !isSoftwareGl;
    this.controls.dampingFactor = 0.06;
    this.controls.target.set(0, 0.78, 0);
    this.controls.minDistance = 0.85;
    this.controls.maxDistance = 18;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.update();

    // Cancel scripted camera tweens when user manually drags OrbitControls
    this.controls.addEventListener('start', () => {
      gsap.killTweensOf(this.camera.position);
      gsap.killTweensOf(this.controls.target);
    });

    // Build Procedural NVIDIA JetBot Model
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.jetbot = buildJetBotModel(maxAniso);
    this.scene.add(this.jetbot.root);

    // Soft Radial Contact Shadow Disc underneath Robot
    const shadowCanvas = document.createElement('canvas');
    shadowCanvas.width = 128;
    shadowCanvas.height = 128;
    const sCtx = shadowCanvas.getContext('2d')!;
    const grad = sCtx.createRadialGradient(64, 64, 10, 64, 64, 60);
    grad.addColorStop(0, 'rgba(0, 0, 0, 0.75)');
    grad.addColorStop(0.65, 'rgba(0, 0, 0, 0.28)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    sCtx.fillStyle = grad;
    sCtx.fillRect(0, 0, 128, 128);
    const shadowTex = new THREE.CanvasTexture(shadowCanvas);

    this.contactShadow = new THREE.Mesh(
      new THREE.PlaneGeometry(2.7, 2.7).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        depthWrite: false,
        opacity: 0.75,
      })
    );
    this.contactShadow.position.y = 0.004;
    this.scene.add(this.contactShadow);

    window.addEventListener('resize', () => {
      const nextAspect = window.innerWidth / window.innerHeight;
      this.camera.aspect = nextAspect;
      this.camera.updateProjectionMatrix();
      for (const qc of this.quadCameras) {
        qc.aspect = nextAspect;
        qc.updateProjectionMatrix();
      }
      this.renderer.setSize(window.innerWidth, window.innerHeight);
    });
  }

  private buildArenaAndLidarVisuals(): void {
    this.arenaGroup = new THREE.Group();
    this.scene.add(this.arenaGroup);

    // Bright White & Gold Architectural Studio Stage (Used in Showroom & Assembly)
    this.studioFloorGroup = new THREE.Group();
    this.studioFloorGroup.name = 'showroom_architectural_stage';
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();

    const floorMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(36, 36).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({
        color: 0xeef1f5,
        roughness: 0.85,
        metalness: 0.04,
      })
    );
    floorMesh.position.y = -0.082;
    floorMesh.receiveShadow = true;
    this.studioFloorGroup.add(floorMesh);

    // Procedural brushed white & gold calibration turntable dial texture
    const dialCanvas = document.createElement('canvas');
    dialCanvas.width = 1024;
    dialCanvas.height = 1024;
    const dctx = dialCanvas.getContext('2d')!;
    const cx = 512;
    const cy = 512;
    const grad = dctx.createRadialGradient(cx, cy, 40, cx, cy, 512);
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(0.55, '#f8fafc');
    grad.addColorStop(0.92, '#eef2f6');
    grad.addColorStop(1, '#e2e8f0');
    dctx.fillStyle = grad;
    dctx.fillRect(0, 0, 1024, 1024);

    // Concentric machined rings
    dctx.strokeStyle = 'rgba(15, 23, 42, 0.1)';
    dctx.lineWidth = 2;
    for (const r of [140, 240, 355, 455]) {
      dctx.beginPath();
      dctx.arc(cx, cy, r, 0, Math.PI * 2);
      dctx.stroke();
    }
    // Crisp gold degree calibration ticks around outer rim
    for (let deg = 0; deg < 360; deg += 5) {
      const rad = (deg * Math.PI) / 180;
      const major = deg % 30 === 0;
      const r0 = major ? 428 : 444;
      const r1 = 456;
      dctx.strokeStyle = major ? 'rgba(202, 138, 4, 0.78)' : 'rgba(15, 23, 42, 0.16)';
      dctx.lineWidth = major ? 3 : 1.5;
      dctx.beginPath();
      dctx.moveTo(cx + Math.cos(rad) * r0, cy + Math.sin(rad) * r0);
      dctx.lineTo(cx + Math.cos(rad) * r1, cy + Math.sin(rad) * r1);
      dctx.stroke();
    }
    // Cardinal datum crosshair
    dctx.strokeStyle = 'rgba(202, 138, 4, 0.34)';
    dctx.lineWidth = 2;
    dctx.beginPath();
    dctx.moveTo(cx - 420, cy);
    dctx.lineTo(cx + 420, cy);
    dctx.moveTo(cx, cy - 420);
    dctx.lineTo(cx, cy + 420);
    dctx.stroke();

    const dialTex = new THREE.CanvasTexture(dialCanvas);
    dialTex.colorSpace = THREE.SRGBColorSpace;
    dialTex.anisotropy = maxAniso;

    // Stepped turntable plinth (top flush at y = -0.003 so wheels sit grounded cleanly at y = 0)
    const plinthBody = new THREE.Mesh(
      new THREE.CylinderGeometry(2.18, 2.26, 0.06, 72),
      new THREE.MeshStandardMaterial({
        color: 0xe2e8f0,
        roughness: 0.48,
        metalness: 0.15,
      })
    );
    plinthBody.position.y = -0.033;
    plinthBody.receiveShadow = true;
    this.studioFloorGroup.add(plinthBody);

    const plinthTop = new THREE.Mesh(
      new THREE.CircleGeometry(2.17, 72).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({
        map: dialTex,
        roughness: 0.62,
        metalness: 0.08,
      })
    );
    plinthTop.position.y = -0.0025;
    plinthTop.receiveShadow = true;
    this.studioFloorGroup.add(plinthTop);

    // Outer lower step ring
    const baseStep = new THREE.Mesh(
      new THREE.CylinderGeometry(2.65, 2.75, 0.024, 72),
      new THREE.MeshStandardMaterial({
        color: 0xe8edf3,
        roughness: 0.72,
        metalness: 0.08,
      })
    );
    baseStep.position.y = -0.07;
    baseStep.receiveShadow = true;
    this.studioFloorGroup.add(baseStep);

    // Signal yellow/gold accent trim ring around plinth top edge
    const goldRing = new THREE.Mesh(
      new THREE.TorusGeometry(2.18, 0.014, 14, 96).rotateX(Math.PI / 2),
      new THREE.MeshStandardMaterial({
        color: 0xeab308,
        roughness: 0.3,
        metalness: 0.65,
      })
    );
    goldRing.position.y = -0.004;
    this.studioFloorGroup.add(goldRing);

    // Wide subtle outer floor ring for architectural perspective
    const floorOuterRing = new THREE.Mesh(
      new THREE.RingGeometry(4.15, 4.2, 96).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({
        color: 0xeab308,
        transparent: true,
        opacity: 0.42,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      })
    );
    floorOuterRing.position.y = -0.079;
    this.studioFloorGroup.add(floorOuterRing);

    // Bright soft studio curved cyclorama backdrop
    const cycMat = new THREE.MeshStandardMaterial({
      color: 0xf4f6f9,
      roughness: 0.94,
      metalness: 0.02,
      side: THREE.BackSide,
    });
    const cyclorama = new THREE.Mesh(
      new THREE.CylinderGeometry(9.2, 9.2, 6.2, 64, 1, true),
      cycMat
    );
    cyclorama.position.y = 3.0;
    this.studioFloorGroup.add(cyclorama);

    // Subtle yellow architectural band on backdrop
    const horizonBand = new THREE.Mesh(
      new THREE.CylinderGeometry(9.12, 9.12, 0.05, 64, 1, true),
      new THREE.MeshBasicMaterial({
        color: 0xfacc15,
        transparent: true,
        opacity: 0.52,
        side: THREE.BackSide,
      })
    );
    horizonBand.position.y = 0.22;
    this.studioFloorGroup.add(horizonBand);

    this.arenaGroup.add(this.studioFloorGroup);

    // Industrial Warehouse Environment & Steel I-Beam Perimeter Walls (Used in Simulator Mode 3)
    this.warehouseArena = buildWarehouseArena(maxAniso, !isSoftwareGl);
    this.arenaGroup.add(this.warehouseArena.envGroup);
    for (const wallObj of this.warehouseArena.wallMeshes) {
      this.obstacleMeshes.push(wallObj);
      const box = this.warehouseArena.wallBounds.get(wallObj);
      if (box) this.scanBounds.set(wallObj, box);
    }

    // Default 6 Industrial Warehouse Obstacles (2 Pallets, 2 Concrete Barriers, 2 Gunmetal Steel Cases)
    const initialObstacles: Array<Omit<ObstacleBox, 'id'> & { kind: WarehouseObstacleKind }> = [
      { x: 4.2, z: 4.5, width: 1.4, depth: 1.4, height: 1.5, color: 0xb48a5a, kind: 'pallet' },
      { x: -4.5, z: 3.8, width: 1.8, depth: 1.2, height: 1.3, color: 0xb48a5a, kind: 'pallet' },
      { x: 0.0, z: 6.8, width: 3.2, depth: 0.8, height: 1.4, color: 0xcfa026, kind: 'barrier' },
      { x: -5.2, z: -4.2, width: 1.5, depth: 1.5, height: 1.6, color: 0x282d35, kind: 'steel_case' },
      { x: 5.0, z: -3.8, width: 1.4, depth: 2.2, height: 1.4, color: 0x282d35, kind: 'steel_case' },
      { x: 0.0, z: -6.5, width: 2.8, depth: 0.9, height: 1.3, color: 0xcfa026, kind: 'barrier' },
    ];
    for (const o of initialObstacles) {
      this.spawnObstacle(o.x, o.z, o.width, o.depth, o.height, o.color, o.kind);
    }

    // Build Toggleable 3D Waypoint Guide Flags (Cờ chỉ dẫn) for Simulator Mode
    this.buildGuideFlags();

    // 360-Degree RPLIDAR Volumetric Sweeping Fan + Precision Laser Beam + Surface Contours + Hit Dots
    const fanPositions = new Float32Array(this.lidarRaysCount * 3 * 3);
    const fanColors = new Float32Array(this.lidarRaysCount * 3 * 4);
    const fanGeo = new THREE.BufferGeometry();
    fanGeo.setAttribute('position', new THREE.BufferAttribute(fanPositions, 3).setUsage(THREE.DynamicDrawUsage));
    fanGeo.setAttribute('color', new THREE.BufferAttribute(fanColors, 4).setUsage(THREE.DynamicDrawUsage));
    this.lidarFanMesh = new THREE.Mesh(
      fanGeo,
      new THREE.MeshBasicMaterial({
        vertexColors: true,
        transparent: true,
        depthWrite: false,
        toneMapped: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
      })
    );
    this.lidarFanMesh.visible = false;
    this.lidarFanMesh.frustumCulled = false;
    this.scene.add(this.lidarFanMesh);

    const linePositions = new Float32Array(this.lidarRaysCount * 2 * 3);
    const lineColors = new Float32Array(this.lidarRaysCount * 2 * 4);
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute('position', new THREE.BufferAttribute(linePositions, 3).setUsage(THREE.DynamicDrawUsage));
    lineGeo.setAttribute('color', new THREE.BufferAttribute(lineColors, 4).setUsage(THREE.DynamicDrawUsage));
    this.lidarLinesMesh = new THREE.LineSegments(
      lineGeo,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        depthWrite: false,
        toneMapped: false,
        blending: THREE.AdditiveBlending,
      })
    );
    this.lidarLinesMesh.visible = false;
    this.lidarLinesMesh.frustumCulled = false;
    this.scene.add(this.lidarLinesMesh);

    const contourPositions = new Float32Array(this.lidarRaysCount * 2 * 3);
    const contourColors = new Float32Array(this.lidarRaysCount * 2 * 4);
    const contourGeo = new THREE.BufferGeometry();
    contourGeo.setAttribute('position', new THREE.BufferAttribute(contourPositions, 3).setUsage(THREE.DynamicDrawUsage));
    contourGeo.setAttribute('color', new THREE.BufferAttribute(contourColors, 4).setUsage(THREE.DynamicDrawUsage));
    this.lidarContourMesh = new THREE.LineSegments(
      contourGeo,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        depthWrite: false,
        toneMapped: false,
        blending: THREE.AdditiveBlending,
      })
    );
    this.lidarContourMesh.visible = false;
    this.lidarContourMesh.frustumCulled = false;
    this.scene.add(this.lidarContourMesh);

    const ptPositions = new Float32Array(this.lidarRaysCount * 3);
    const ptColors = new Float32Array(this.lidarRaysCount * 3);
    const ptGeo = new THREE.BufferGeometry();
    ptGeo.setAttribute('position', new THREE.BufferAttribute(ptPositions, 3).setUsage(THREE.DynamicDrawUsage));
    ptGeo.setAttribute('color', new THREE.BufferAttribute(ptColors, 3).setUsage(THREE.DynamicDrawUsage));
    this.lidarPointsMesh = new THREE.Points(
      ptGeo,
      new THREE.PointsMaterial({
        size: LIDAR_VISUAL_CONFIG.hitDotSize,
        map: createLidarDotTexture(),
        transparent: true,
        depthWrite: false,
        toneMapped: false,
        blending: THREE.AdditiveBlending,
        vertexColors: true,
        sizeAttenuation: true,
      })
    );
    this.lidarPointsMesh.visible = false;
    this.lidarPointsMesh.frustumCulled = false;
    this.scene.add(this.lidarPointsMesh);

    // Reusable floor highlight footprint for hovered / selected / dragged Mode 3 obstacles
    this.simObstacleHighlight = new THREE.Group();
    const borderGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-0.5, 0, -0.5),
      new THREE.Vector3(0.5, 0, -0.5),
      new THREE.Vector3(0.5, 0, 0.5),
      new THREE.Vector3(-0.5, 0, 0.5),
    ]);
    this.simHighlightBorderMat = new THREE.LineBasicMaterial({
      color: 0xa3e635,
      transparent: true,
      opacity: 0.95,
      depthTest: false,
    });
    const borderLoop = new THREE.LineLoop(borderGeo, this.simHighlightBorderMat);
    borderLoop.renderOrder = 10;
    this.simObstacleHighlight.add(borderLoop);

    this.simHighlightFillMat = new THREE.MeshBasicMaterial({
      color: 0xa3e635,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
    });
    const fillPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
      this.simHighlightFillMat
    );
    fillPlane.position.y = -0.005;
    this.simObstacleHighlight.add(fillPlane);
    this.simObstacleHighlight.visible = false;
    this.arenaGroup.add(this.simObstacleHighlight);

    this.setArenaObstaclesVisible(false);
  }

  private initAprilTagMazeAndCodeDrawer(): void {
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.mazeScene = buildAprilTagMazeScene(maxAniso, !isSoftwareGl);
    this.scene.add(this.mazeScene.root);

    this.codeExecutor.trail.root.visible = false;
    this.scene.add(this.codeExecutor.trail.root);

    const domEl = this.renderer.domElement;

    const updatePointerNdc = (e: PointerEvent) => {
      const rect = domEl.getBoundingClientRect();
      this.dragPointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.dragPointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    };

    const getSimulatorRayCamera = (
      e: PointerEvent,
      forcedQuadIdx: number | null = null
    ): { cam: THREE.PerspectiveCamera; quadIdx: number | null } => {
      const rect = domEl.getBoundingClientRect();
      if (this.simCameraPreset === 'quad') {
        const halfW = rect.width / 2;
        const halfH = rect.height / 2;
        const relX = e.clientX - rect.left;
        const relY = e.clientY - rect.top;
        const quadIdx =
          forcedQuadIdx !== null
            ? forcedQuadIdx
            : (relY >= halfH ? 2 : 0) + (relX >= halfW ? 1 : 0);
        const qLeft = quadIdx % 2 === 1 ? halfW : 0;
        const qTop = quadIdx >= 2 ? halfH : 0;
        this.dragPointerNdc.x = ((relX - qLeft) / Math.max(1, halfW)) * 2 - 1;
        this.dragPointerNdc.y = -((relY - qTop) / Math.max(1, halfH)) * 2 + 1;
        return { cam: this.quadCameras[quadIdx] ?? this.camera, quadIdx };
      }
      updatePointerNdc(e);
      return { cam: this.camera, quadIdx: null };
    };

    const pickSimulatorObstacle = (
      e: PointerEvent
    ): { obs: ObstacleBox; mesh: THREE.Object3D; quadIdx: number | null } | null => {
      const { cam, quadIdx } = getSimulatorRayCamera(e);
      const draggableMeshes = this.obstacleMeshes.filter((m) => m.name !== 'arena_wall');
      if (draggableMeshes.length === 0) return null;
      this.dragRaycaster.setFromCamera(this.dragPointerNdc, cam);
      const hits = this.dragRaycaster.intersectObjects(draggableMeshes, true);
      if (hits.length === 0) return null;
      let cur: THREE.Object3D | null = hits[0].object;
      while (cur && !cur.userData.obstacleId) {
        cur = cur.parent;
      }
      if (!cur) return null;
      const obsId = String(cur.userData.obstacleId);
      const obs = this.obstacles.find((o) => o.id === obsId);
      if (!obs) return null;
      return { obs, mesh: cur, quadIdx };
    };

    domEl.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;

      if (this.mode === 'simulator') {
        const picked = pickSimulatorObstacle(e);
        if (!picked) {
          if (this.selectedSimObstacle) {
            this.selectedSimObstacle = null;
            this.syncSimObstacleHighlight();
            this.syncObstacleCustomizerUI();
            this.updateSimStatusBar();
          }
          return;
        }
        const { cam } = getSimulatorRayCamera(e, picked.quadIdx);
        this.dragRaycaster.setFromCamera(this.dragPointerNdc, cam);
        let offsetX = 0;
        let offsetZ = 0;
        if (this.dragRaycaster.ray.intersectPlane(this.dragPlane, this.dragIntersect)) {
          offsetX = picked.obs.x - this.dragIntersect.x;
          offsetZ = picked.obs.z - this.dragIntersect.z;
        }
        this.activeSimDrag = {
          obs: picked.obs,
          mesh: picked.mesh,
          offsetX,
          offsetZ,
          quadCamIndex: picked.quadIdx,
        };
        this.selectedSimObstacle = { obs: picked.obs, mesh: picked.mesh };
        this.hoveredSimObstacle = null;
        this.controls.enabled = false;
        domEl.style.cursor = 'grabbing';
        this.syncSimObstacleHighlight();
        this.syncObstacleCustomizerUI();
        this.updateSimStatusBar();
        return;
      }

      if (this.mode === 'showroom') {
        this.showroomPointerDown = { x: e.clientX, y: e.clientY, active: true };
        return;
      }

      if (this.mode !== 'apriltag') return;
      updatePointerNdc(e);
      this.dragRaycaster.setFromCamera(this.dragPointerNdc, this.camera);
      const hits = this.dragRaycaster.intersectObjects(
        this.mazeScene.getDraggables(),
        false
      );
      if (hits.length === 0) return;

      const hitObj = hits[0].object;
      const dragType = hitObj.userData.dragType;
      if (dragType === 'apriltag') {
        const tagId = Number(hitObj.userData.tagId);
        const board = this.mazeScene.tagBoards.find((b) => b.tagId === tagId);
        if (board) {
          this.activeDragTarget = { kind: 'apriltag', board };
          this.selectedTagBoard = board;
          this.controls.enabled = false;
          domEl.style.cursor = 'grabbing';
        }
      } else if (dragType === 'obstacle') {
        const obsId = String(hitObj.userData.obstacleId);
        const obstacle = this.mazeScene.obstacles.find((o) => o.id === obsId);
        if (obstacle) {
          this.activeDragTarget = { kind: 'obstacle', obstacle };
          this.controls.enabled = false;
          domEl.style.cursor = 'grabbing';
        }
      }
    });

    domEl.addEventListener('pointermove', (e) => {
      if (this.mode === 'simulator') {
        if (this.activeSimDrag) {
          const { cam } = getSimulatorRayCamera(e, this.activeSimDrag.quadCamIndex);
          this.dragRaycaster.setFromCamera(this.dragPointerNdc, cam);
          if (!this.dragRaycaster.ray.intersectPlane(this.dragPlane, this.dragIntersect)) {
            return;
          }
          this.moveSimulatorObstacle(
            this.activeSimDrag.obs,
            this.activeSimDrag.mesh,
            this.dragIntersect.x + this.activeSimDrag.offsetX,
            this.dragIntersect.z + this.activeSimDrag.offsetZ
          );
          return;
        }
        // Lightweight hover affordance when pointer is over a draggable obstacle
        if (e.buttons === 0) {
          const hovered = pickSimulatorObstacle(e);
          this.hoveredSimObstacle = hovered
            ? { obs: hovered.obs, mesh: hovered.mesh }
            : null;
          domEl.style.cursor = hovered ? 'grab' : '';
          this.syncSimObstacleHighlight();
        }
        return;
      }

      if (this.mode === 'showroom') {
        if (e.target !== domEl || e.buttons !== 0) {
          this.clearPartHoverHighlight();
          return;
        }
        updatePointerNdc(e);
        this.dragRaycaster.setFromCamera(this.dragPointerNdc, this.camera);
        const hits = this.dragRaycaster.intersectObject(this.jetbot.root, true);
        const hsId = hits.length > 0 ? this.resolveHotspotIdFromObject(hits[0].object) : null;
        if (hsId !== null) {
          this.applyPartHoverHighlight(hsId, e.clientX, e.clientY);
          domEl.style.cursor = 'pointer';
        } else {
          this.clearPartHoverHighlight();
          domEl.style.cursor = '';
        }
        return;
      }

      if (this.mode !== 'apriltag') return;
      updatePointerNdc(e);
      if (!this.activeDragTarget) return;

      this.dragRaycaster.setFromCamera(this.dragPointerNdc, this.camera);
      if (!this.dragRaycaster.ray.intersectPlane(this.dragPlane, this.dragIntersect)) {
        return;
      }

      const limit = ROOM_HALF_M - 0.16;
      const cx = Math.max(-limit, Math.min(limit, this.dragIntersect.x));
      const cz = Math.max(-limit, Math.min(limit, this.dragIntersect.z));

      if (this.activeDragTarget.kind === 'apriltag') {
        this.activeDragTarget.board.group.position.set(cx, 0, cz);
      } else {
        const obs = this.activeDragTarget.obstacle;
        obs.mesh.position.set(cx, obs.height / 2, cz);
        obs.x = cx;
        obs.z = cz;
      }
    });

    const endDrag = (e?: PointerEvent) => {
      if (this.activeSimDrag) {
        this.activeSimDrag = null;
        this.controls.enabled = true;
        domEl.style.cursor = this.hoveredSimObstacle ? 'grab' : '';
        this.syncSimObstacleHighlight();
      }
      if (this.mode === 'showroom' && this.showroomPointerDown.active) {
        this.showroomPointerDown.active = false;
        if (e && e.type === 'pointerup' && e.target === domEl) {
          const dx = e.clientX - this.showroomPointerDown.x;
          const dy = e.clientY - this.showroomPointerDown.y;
          if (Math.hypot(dx, dy) < 6) {
            updatePointerNdc(e);
            this.dragRaycaster.setFromCamera(this.dragPointerNdc, this.camera);
            const hits = this.dragRaycaster.intersectObject(this.jetbot.root, true);
            if (hits.length > 0) {
              const hotspotId = this.resolveHotspotIdFromObject(hits[0].object);
              if (hotspotId !== null) {
                this.selectHotspot(hotspotId);
              }
            }
          }
        }
      }
      if (!this.activeDragTarget) return;
      this.activeDragTarget = null;
      this.controls.enabled = true;
      domEl.style.cursor = '';
    };
    domEl.addEventListener('pointerup', endDrag);
    domEl.addEventListener('pointercancel', endDrag);
    domEl.addEventListener('pointerleave', () => this.clearPartHoverHighlight());
    window.addEventListener('pointerup', endDrag);
  }

  private getHotspotGroups(id: number): THREE.Object3D[] {
    const g = this.jetbot.groups;
    switch (id) {
      case 1: return [g.rplidarAssy];
      case 2: return [g.jetsonNano];
      case 3: return [g.cameraAssy];
      case 4: return [g.wavesharePcb];
      case 5: return [g.battery];
      case 6: return [g.motors, g.leftWheel, g.rightWheel];
      case 7: return [g.frontCaster, g.rearCaster];
      case 8: return [g.antennas, g.smaConnectors];
      default: return [];
    }
  }

  private applyPartHoverHighlight(id: number, clientX: number, clientY: number): void {
    const tooltip = document.getElementById('part-hover-tooltip');
    const hs = JETBOT_HOTSPOTS.find((h) => h.id === id);
    if (tooltip && hs) {
      tooltip.textContent = `${hs.id}. ${hs.name}`;
      tooltip.style.transform = `translate3d(${Math.min(clientX + 14, window.innerWidth - 260)}px, ${Math.max(64, clientY - 14)}px, 0)`;
      tooltip.classList.remove('hidden');
    }

    if (this.hoveredHotspotId === id) return;
    this.clearPartHoverMaterials();
    this.hoveredHotspotId = id;

    const groups = this.getHotspotGroups(id);
    for (const grp of groups) {
      grp.traverse((child) => {
        if (!(child instanceof THREE.Mesh)) return;
        const mats = Array.isArray(child.material) ? child.material : [child.material];
        if (!this.clonedHoverMeshes.has(child)) {
          const cloned = mats.map((m) => (m instanceof THREE.MeshStandardMaterial ? m.clone() : m));
          child.material = Array.isArray(child.material) ? cloned : cloned[0];
          this.clonedHoverMeshes.add(child);
        }
        const activeMats = Array.isArray(child.material) ? child.material : [child.material];
        for (const m of activeMats) {
          if (m instanceof THREE.MeshStandardMaterial && !this.hoveredPartSavedEmissives.has(m)) {
            this.hoveredPartSavedEmissives.set(m, {
              color: m.emissive.getHex(),
              intensity: m.emissiveIntensity,
            });
            m.emissive.setHex(0xfacc15);
            m.emissiveIntensity = Math.max(m.emissiveIntensity, 0.45);
          }
        }
      });
    }
  }

  private clearPartHoverMaterials(): void {
    this.hoveredPartSavedEmissives.forEach((saved, mat) => {
      mat.emissive.setHex(saved.color);
      mat.emissiveIntensity = saved.intensity;
    });
    this.hoveredPartSavedEmissives.clear();
    this.hoveredHotspotId = null;
  }

  private clearPartHoverHighlight(): void {
    this.clearPartHoverMaterials();
    document.getElementById('part-hover-tooltip')?.classList.add('hidden');
    if (this.mode === 'showroom') {
      this.renderer.domElement.style.cursor = '';
    }
  }

  private buildGuideFlags(): void {
    this.guideFlagsGroup = new THREE.Group();
    this.guideFlagsGroup.name = 'sim_guide_flags';

    const waypoints: Array<[number, number, string]> = [
      [-4.6, 4.4, '1'],
      [0.0, 5.1, '2'],
      [4.6, 4.4, '3'],
      [4.6, -4.4, '4'],
      [0.0, -5.1, '5'],
      [-4.6, -4.4, '6'],
    ];

    // Subtle dashed yellow route loop connecting all flags
    const loopPts = waypoints.map(([x, z]) => new THREE.Vector3(x, 0.025, z));
    loopPts.push(new THREE.Vector3(waypoints[0][0], 0.025, waypoints[0][1]));
    const loopGeo = new THREE.BufferGeometry().setFromPoints(loopPts);
    const loopLine = new THREE.Line(
      loopGeo,
      new THREE.LineDashedMaterial({
        color: 0xeab308,
        dashSize: 0.42,
        gapSize: 0.24,
        transparent: true,
        opacity: 0.85,
      })
    );
    loopLine.computeLineDistances();
    this.guideFlagsGroup.add(loopLine);

    const poleMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.35,
      metalness: 0.65,
    });
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0xfacc15,
      roughness: 0.42,
      metalness: 0.2,
    });

    for (const [wx, wz, label] of waypoints) {
      const flagWrap = new THREE.Group();
      flagWrap.position.set(wx, 0, wz);

      // Weighted circular floor marker pad
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.26, 0.05, 20), baseMat);
      base.position.y = 0.025;
      flagWrap.add(base);

      // Vertical mast
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 1.45, 10), poleMat);
      pole.position.y = 0.75;
      flagWrap.add(pole);

      // Finial cap
      const cap = new THREE.Mesh(new THREE.SphereGeometry(0.05, 10, 10), baseMat);
      cap.position.y = 1.48;
      flagWrap.add(cap);

      // High-contrast numbered yellow/slate pennant banner
      const fCanvas = document.createElement('canvas');
      fCanvas.width = 256;
      fCanvas.height = 128;
      const fctx = fCanvas.getContext('2d')!;
      fctx.fillStyle = '#facc15';
      fctx.fillRect(0, 0, 256, 128);
      fctx.fillStyle = '#0f172a';
      fctx.fillRect(0, 0, 28, 128);
      fctx.fillRect(0, 108, 256, 20);
      fctx.font = 'bold 64px Chakra Petch, sans-serif';
      fctx.textAlign = 'center';
      fctx.textBaseline = 'middle';
      fctx.fillText(`#${label}`, 138, 58);

      const fTex = new THREE.CanvasTexture(fCanvas);
      fTex.colorSpace = THREE.SRGBColorSpace;
      const flagMesh = new THREE.Mesh(
        new THREE.PlaneGeometry(0.68, 0.34),
        new THREE.MeshStandardMaterial({
          map: fTex,
          roughness: 0.6,
          metalness: 0.05,
          side: THREE.DoubleSide,
        })
      );
      flagMesh.position.set(0.36, 1.24, 0);
      flagWrap.add(flagMesh);

      this.guideFlagsGroup.add(flagWrap);
    }

    this.guideFlagsGroup.visible = false;
    this.arenaGroup.add(this.guideFlagsGroup);
  }

  private resolveHotspotIdFromObject(obj: THREE.Object3D): number | null {
    const g = this.jetbot.groups;
    const mapping: Array<[THREE.Object3D, number]> = [
      [g.rplidarAssy, 1],
      [g.jetsonNano, 2],
      [g.cameraAssy, 3],
      [g.wavesharePcb, 4],
      [g.battery, 5],
      [g.motors, 6],
      [g.leftWheel, 6],
      [g.rightWheel, 6],
      [g.frontCaster, 7],
      [g.rearCaster, 7],
      [g.antennas, 8],
      [g.smaConnectors, 8],
    ];
    let cur: THREE.Object3D | null = obj;
    while (cur) {
      for (const [grp, id] of mapping) {
        if (cur === grp) return id;
      }
      cur = cur.parent;
    }
    return null;
  }

  private moveSimulatorObstacle(
    obs: ObstacleBox,
    mesh: THREE.Object3D,
    targetX: number,
    targetZ: number
  ): void {
    const innerHalf = ARENA_WALL_CENTER - ARENA_WALL_THICKNESS / 2 - 0.12;
    const maxX = Math.max(0.5, innerHalf - obs.width / 2);
    const maxZ = Math.max(0.5, innerHalf - obs.depth / 2);
    let nx = Math.max(-maxX, Math.min(maxX, targetX));
    let nz = Math.max(-maxZ, Math.min(maxZ, targetZ));

    // Keep obstacle from being dropped directly on top of the robot chassis
    const dx = this.pose.x - nx;
    const dz = this.pose.z - nz;
    const clampedDx = dx - Math.max(-obs.width / 2, Math.min(dx, obs.width / 2));
    const clampedDz = dz - Math.max(-obs.depth / 2, Math.min(dz, obs.depth / 2));
    const minClear = 1.24;
    const distSq = clampedDx * clampedDx + clampedDz * clampedDz;
    if (distSq < minClear * minClear) {
      if (distSq < 1e-6) {
        const pushX = nx >= this.pose.x ? 1 : -1;
        nx = this.pose.x + pushX * (obs.width / 2 + minClear);
      } else {
        const dist = Math.sqrt(distSq);
        const push = minClear - dist;
        nx -= (clampedDx / dist) * push;
        nz -= (clampedDz / dist) * push;
      }
      nx = Math.max(-maxX, Math.min(maxX, nx));
      nz = Math.max(-maxZ, Math.min(maxZ, nz));
    }

    obs.x = Number(nx.toFixed(3));
    obs.z = Number(nz.toFixed(3));
    mesh.position.set(obs.x, 0, obs.z);

    const box = this.scanBounds.get(mesh);
    if (box) {
      box.min.set(obs.x - obs.width / 2, 0, obs.z - obs.depth / 2);
      box.max.set(obs.x + obs.width / 2, obs.height, obs.z + obs.depth / 2);
    }
    this.syncSimObstacleHighlight();
  }

  private rotateSelectedSimObstacle(): void {
    if (!this.selectedSimObstacle) return;
    const { obs, mesh } = this.selectedSimObstacle;
    mesh.rotation.y += Math.PI / 2;
    const prevW = obs.width;
    obs.width = obs.depth;
    obs.depth = prevW;
    this.moveSimulatorObstacle(obs, mesh, obs.x, obs.z);
  }

  private deleteSelectedSimObstacle(): void {
    if (!this.selectedSimObstacle) return;
    const { obs, mesh } = this.selectedSimObstacle;
    const obsIdx = this.obstacles.findIndex((o) => o.id === obs.id);
    if (obsIdx >= 0) this.obstacles.splice(obsIdx, 1);
    const meshIdx = this.obstacleMeshes.indexOf(mesh);
    if (meshIdx >= 0) this.obstacleMeshes.splice(meshIdx, 1);
    this.simObstacleMeta.delete(obs.id);
    this.scanBounds.delete(mesh);
    this.arenaGroup.remove(mesh);
    this.selectedSimObstacle = null;
    this.hoveredSimObstacle = null;
    this.activeSimDrag = null;
    this.controls.enabled = true;
    this.renderer.domElement.style.cursor = '';
    this.syncSimObstacleHighlight();
    this.syncObstacleCustomizerUI();
    this.updateSimStatusBar();
  }

  private syncSimObstacleHighlight(): void {
    if (!this.simObstacleHighlight) return;
    const active = this.activeSimDrag ?? this.selectedSimObstacle ?? this.hoveredSimObstacle;
    if (this.mode !== 'simulator' || !active) {
      this.simObstacleHighlight.visible = false;
      return;
    }
    const isSelected = Boolean(this.activeSimDrag || this.selectedSimObstacle);
    const accentHex = isSelected ? 0xca8a04 : 0x0284c7;
    this.simHighlightBorderMat.color.setHex(accentHex);
    this.simHighlightFillMat.color.setHex(accentHex);
    this.simHighlightFillMat.opacity = this.activeSimDrag ? 0.24 : isSelected ? 0.16 : 0.1;
    this.simObstacleHighlight.position.set(active.obs.x, 0.035, active.obs.z);
    this.simObstacleHighlight.scale.set(active.obs.width + 0.18, 1, active.obs.depth + 0.18);
    this.simObstacleHighlight.visible = true;
  }

  private syncObstacleCustomizerUI(): void {
    const label = document.getElementById('obs-cust-target-label');
    const updateBtn = document.getElementById('btn-obs-update-sel') as HTMLButtonElement | null;
    const deleteBtn = document.getElementById('btn-obs-delete-sel') as HTMLButtonElement | null;
    const kindSel = document.getElementById('obs-kind-select') as HTMLSelectElement | null;
    const wSlider = document.getElementById('obs-width-slider') as HTMLInputElement | null;
    const dSlider = document.getElementById('obs-depth-slider') as HTMLInputElement | null;
    const hSlider = document.getElementById('obs-height-slider') as HTMLInputElement | null;
    const wVal = document.getElementById('obs-width-val');
    const dVal = document.getElementById('obs-depth-val');
    const hVal = document.getElementById('obs-height-val');

    const sel = this.selectedSimObstacle;
    if (updateBtn) updateBtn.disabled = !sel;
    if (deleteBtn) deleteBtn.disabled = !sel;

    if (!sel) {
      if (label) label.textContent = 'Đang chọn: chưa chọn (áp dụng khi tạo mới)';
      return;
    }

    const meta = this.simObstacleMeta.get(sel.obs.id);
    const kindNames: Record<WarehouseObstacleKind, string> = {
      pallet: 'Pallet gỗ',
      barrier: 'Khối chắn',
      steel_case: 'Thùng thiết bị',
    };
    const kind = meta?.kind ?? 'pallet';
    if (label) label.textContent = `Đang chọn: ${kindNames[kind]} (${sel.obs.width.toFixed(1)}×${sel.obs.depth.toFixed(1)}m)`;
    if (kindSel) kindSel.value = kind;
    if (wSlider) wSlider.value = String(sel.obs.width.toFixed(1));
    if (dSlider) dSlider.value = String(sel.obs.depth.toFixed(1));
    if (hSlider) hSlider.value = String(sel.obs.height.toFixed(1));
    if (wVal) wVal.textContent = sel.obs.width.toFixed(1);
    if (dVal) dVal.textContent = sel.obs.depth.toFixed(1);
    if (hVal) hVal.textContent = sel.obs.height.toFixed(1);

    this.customObsColor = meta?.customColor;
    document.querySelectorAll<HTMLButtonElement>('.obs-swatch-btn').forEach((sw) => {
      const v = sw.getAttribute('data-obs-color') ?? 'default';
      const active =
        (v === 'default' && meta?.customColor === undefined) ||
        (v !== 'default' && Number(v) === meta?.customColor);
      sw.classList.toggle('active', active);
    });
  }

  private replaceSelectedSimObstacle(
    kind: WarehouseObstacleKind,
    width: number,
    depth: number,
    height: number,
    customColor?: number
  ): void {
    if (!this.selectedSimObstacle) return;
    const { obs, mesh } = this.selectedSimObstacle;
    const oldX = obs.x;
    const oldZ = obs.z;

    // Remove old mesh cleanly
    const meshIdx = this.obstacleMeshes.indexOf(mesh);
    if (meshIdx >= 0) this.obstacleMeshes.splice(meshIdx, 1);
    this.scanBounds.delete(mesh);
    this.arenaGroup.remove(mesh);

    obs.width = width;
    obs.depth = depth;
    obs.height = height;
    if (customColor !== undefined) obs.color = customColor;
    this.simObstacleMeta.set(obs.id, { kind, customColor });

    const newGroup = this.warehouseArena.createObstacleMesh(
      kind,
      width,
      height,
      depth,
      !isSoftwareGl,
      customColor
    );
    newGroup.position.set(oldX, 0, oldZ);
    newGroup.visible = this.mode === 'simulator' || this.mode === 'hand';
    newGroup.userData.obstacleId = obs.id;
    this.arenaGroup.add(newGroup);
    this.obstacleMeshes.push(newGroup);
    this.scanBounds.set(
      newGroup,
      new THREE.Box3(
        new THREE.Vector3(oldX - width / 2, 0, oldZ - depth / 2),
        new THREE.Vector3(oldX + width / 2, height, oldZ + depth / 2)
      )
    );
    this.selectedSimObstacle = { obs, mesh: newGroup };
    this.moveSimulatorObstacle(obs, newGroup, oldX, oldZ);
    this.syncObstacleCustomizerUI();
    this.updateSimStatusBar();
  }

  private setAddObstacleMenuOpen(open: boolean): void {
    const menu = document.getElementById('add-obstacle-menu');
    const caretBtn = document.getElementById('btn-add-obstacle-caret');
    menu?.classList.toggle('hidden', !open);
    caretBtn?.setAttribute('aria-expanded', String(open));
  }

  private setSelectedSpawnKind(choice: WarehouseObstacleKind | 'random'): void {
    this.selectedSpawnKind = choice;
    const labelMap: Record<WarehouseObstacleKind | 'random', { text: string; swatch: string }> = {
      pallet: { text: '+ Thêm: Pallet gỗ', swatch: 'swatch-pallet' },
      barrier: { text: '+ Thêm: Khối bê tông', swatch: 'swatch-barrier' },
      steel_case: { text: '+ Thêm: Thùng thép', swatch: 'swatch-steel' },
      random: { text: '+ Thêm: Ngẫu nhiên', swatch: 'swatch-random' },
    };
    const meta = labelMap[choice];
    const labelEl = document.getElementById('add-obstacle-label');
    if (labelEl) labelEl.textContent = meta.text;
    const swatchEl = document.getElementById('add-obstacle-swatch');
    if (swatchEl) swatchEl.className = `spawn-swatch ${meta.swatch}`;

    document.querySelectorAll<HTMLButtonElement>('#add-obstacle-menu [data-spawn-kind]').forEach((item) => {
      const isSelected = item.getAttribute('data-spawn-kind') === choice;
      item.classList.toggle('active', isSelected);
      item.setAttribute('aria-checked', String(isSelected));
    });
  }

  private spawnRandomWarehouseObstacle(
    choice: WarehouseObstacleKind | 'random' = 'random'
  ): void {
    const kinds: WarehouseObstacleKind[] = ['pallet', 'barrier', 'steel_case'];
    const kind: WarehouseObstacleKind =
      choice === 'random'
        ? kinds[Math.floor(Math.random() * kinds.length)]
        : choice;

    let width: number;
    let depth: number;
    let height: number;
    let color: number;

    if (kind === 'pallet') {
      width = 1.35 + Math.random() * 0.55;
      depth = 1.2 + Math.random() * 0.45;
      height = 1.25 + Math.random() * 0.4;
      color = 0xb48a5a;
    } else if (kind === 'barrier') {
      const longSide = 2.4 + Math.random() * 0.85;
      const shortSide = 0.8 + Math.random() * 0.22;
      const vertical = Math.random() < 0.5;
      width = vertical ? shortSide : longSide;
      depth = vertical ? longSide : shortSide;
      height = 1.25 + Math.random() * 0.2;
      color = 0xcfa026;
    } else {
      width = 1.3 + Math.random() * 0.55;
      depth = 1.3 + Math.random() * 0.7;
      height = 1.35 + Math.random() * 0.4;
      color = 0x282d35;
    }

    const innerHalf = ARENA_WALL_CENTER - ARENA_WALL_THICKNESS / 2;
    const maxX = Math.max(1, innerHalf - width / 2 - 0.55);
    const maxZ = Math.max(1, innerHalf - depth / 2 - 0.55);

    const isClear = (cx: number, cz: number, minObstacleGap: number): boolean => {
      // Keep safe clearance around robot
      const rdx = this.pose.x - cx;
      const rdz = this.pose.z - cz;
      const nearX = rdx - Math.max(-width / 2, Math.min(rdx, width / 2));
      const nearZ = rdz - Math.max(-depth / 2, Math.min(rdz, depth / 2));
      if (Math.hypot(nearX, nearZ) < 2.0) return false;

      // Keep clear of existing obstacles
      for (const existing of this.obstacles) {
        const sepX = Math.abs(cx - existing.x) - (width + existing.width) / 2;
        const sepZ = Math.abs(cz - existing.z) - (depth + existing.depth) / 2;
        if (sepX < minObstacleGap && sepZ < minObstacleGap) return false;
      }
      return true;
    };

    for (const gap of [0.75, 0.2]) {
      for (let attempt = 0; attempt < 48; attempt++) {
        const x = (Math.random() * 2 - 1) * maxX;
        const z = (Math.random() * 2 - 1) * maxZ;
        if (isClear(x, z, gap)) {
          this.spawnObstacle(
            Number(x.toFixed(2)),
            Number(z.toFixed(2)),
            Number(width.toFixed(2)),
            Number(depth.toFixed(2)),
            Number(height.toFixed(2)),
            color,
            kind
          );
          return;
        }
      }
    }
  }

  private spawnObstacle(
    x: number,
    z: number,
    width = 1.4,
    depth = 1.4,
    height = 1.4,
    color = 0xeab308,
    kind?: WarehouseObstacleKind,
    customColor?: number
  ): void {
    const id = `obs_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const obs: ObstacleBox = { id, x, z, width, depth, height, color: customColor ?? color };
    this.obstacles.push(obs);

    const kinds: WarehouseObstacleKind[] = ['pallet', 'barrier', 'steel_case'];
    const resolvedKind = kind ?? kinds[this.obstacleSpawnCounter % kinds.length];
    this.obstacleSpawnCounter++;
    this.simObstacleMeta.set(id, { kind: resolvedKind, customColor });

    const propGroup = this.warehouseArena.createObstacleMesh(
      resolvedKind,
      width,
      height,
      depth,
      !isSoftwareGl,
      customColor
    );
    propGroup.position.set(x, 0, z);
    propGroup.visible = this.mode === 'simulator' || this.mode === 'hand';
    propGroup.userData.obstacleId = id;
    this.arenaGroup.add(propGroup);
    this.obstacleMeshes.push(propGroup);
    // Exact bounding box matching ObstacleBox so collision and LiDAR hits align precisely
    this.scanBounds.set(
      propGroup,
      new THREE.Box3(
        new THREE.Vector3(x - width / 2, 0, z - depth / 2),
        new THREE.Vector3(x + width / 2, height, z + depth / 2)
      )
    );
    this.updateSimStatusBar();
  }

  private clearCustomObstacles(): void {
    this.obstacles = [];
    this.simObstacleMeta.clear();
    this.selectedSimObstacle = null;
    this.hoveredSimObstacle = null;
    this.activeSimDrag = null;
    for (let i = this.obstacleMeshes.length - 1; i >= 0; i--) {
      const m = this.obstacleMeshes[i];
      if (m.name !== 'arena_wall') {
        this.scanBounds.delete(m);
        this.arenaGroup.remove(m);
        this.obstacleMeshes.splice(i, 1);
      }
    }
    this.syncSimObstacleHighlight();
    this.syncObstacleCustomizerUI();
    this.updateSimStatusBar();
  }

  private setLidarVisualsVisible(visible: boolean): void {
    this.lidarFanMesh.visible = visible;
    this.lidarLinesMesh.visible = visible;
    this.lidarContourMesh.visible = visible;
    this.lidarPointsMesh.visible = visible;
  }

  private setArenaObstaclesVisible(visible: boolean): void {
    if (this.warehouseArena) {
      this.warehouseArena.envGroup.visible = visible;
    }
    if (this.studioFloorGroup) {
      this.studioFloorGroup.visible = !visible;
    }
    for (const m of this.obstacleMeshes) {
      if (m.name !== 'arena_wall') {
        m.visible = visible;
      }
    }
    if (this.guideFlagsGroup) {
      this.guideFlagsGroup.visible = visible && this.guideFlagsVisible;
    }
    this.setLidarVisualsVisible(visible && this.lidarScanEnabled && this.powerOn);
  }

  private initUI(): void {
    // 1. Mode Switching Tabs
    const modeBtns = document.querySelectorAll<HTMLButtonElement>('[data-mode-btn]');
    modeBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const nextMode = btn.getAttribute('data-mode-btn') as AppMode;
        if (nextMode) this.switchMode(nextMode);
      });
    });

    // 2. Build 8 Hotspot Pins (3D Overlay) & 8 Dock Buttons
    const hotspotsLayer = document.getElementById('hotspots-layer')!;
    const dockContainer = document.getElementById('hotspot-buttons-container')!;

    for (const hs of JETBOT_HOTSPOTS) {
      // Projected 3D pin (vibrant subsystem-colored numbered marker, reveals label on hover/active)
      const pin = document.createElement('button');
      pin.type = 'button';
      pin.className = 'hotspot-pin';
      pin.setAttribute('data-hotspot-id', String(hs.id));
      pin.title = `${hs.id}. ${hs.name} — Nhấp để xem chi tiết`;
      pin.setAttribute('aria-label', `Hotspot ${hs.id}: ${hs.name}`);
      pin.innerHTML = `<span class="pin-num">${hs.id}</span><span class="pin-label">${hs.name}</span>`;
      pin.addEventListener('click', () => this.selectHotspot(hs.id));
      hotspotsLayer.appendChild(pin);
      this.hotspotPinEls.set(hs.id, pin);

      // Left CAD Outliner item (borderless row with 2-digit index, full name, location, chevron)
      const dBtn = document.createElement('button');
      dBtn.type = 'button';
      dBtn.className = 'hotspot-dock-btn';
      dBtn.title = `${hs.id}. ${hs.name} (${hs.locationLabel})`;
      dBtn.setAttribute('data-hotspot-dock', String(hs.id));
      const idxLabel = String(hs.id).padStart(2, '0');
      dBtn.innerHTML = `
        <span class="num-badge">${idxLabel}</span>
        <span class="comp-btn-text">
          <span class="comp-btn-name">${hs.name}</span>
          <span class="comp-btn-loc">${hs.locationLabel}</span>
        </span>
        <svg class="comp-chevron" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <polyline points="9 18 15 12 9 6" />
        </svg>
      `;
      dBtn.addEventListener('click', () => this.selectHotspot(hs.id));
      dockContainer.appendChild(dBtn);
    }

    // Collapsible Left Component Explorer Panel (rotates SVG chevron smoothly via CSS)
    const explorerPanel = document.getElementById('component-explorer-panel');
    const explorerCollapseBtn = document.getElementById('btn-explorer-collapse');
    explorerCollapseBtn?.addEventListener('click', () => {
      if (!explorerPanel) return;
      const collapsed = explorerPanel.classList.toggle('collapsed');
      explorerCollapseBtn.setAttribute('aria-expanded', String(!collapsed));
    });

    // Explorer Segmented Tabs: Cấu tạo (8) vs Ảnh thực tế (10)
    document.querySelectorAll<HTMLButtonElement>('[data-explorer-tab]').forEach((tabBtn) => {
      tabBtn.addEventListener('click', () => {
        const nextTab = tabBtn.getAttribute('data-explorer-tab');
        if (nextTab === 'parts' || nextTab === 'photos') {
          this.setExplorerTab(nextTab);
        }
      });
    });

    // Showroom Bottom Dock quick button for Ảnh thực tế
    document.getElementById('btn-dock-real-photos')?.addEventListener('click', () => {
      const panel = document.getElementById('component-explorer-panel');
      if (panel?.classList.contains('collapsed')) {
        panel.classList.remove('collapsed');
        explorerCollapseBtn?.setAttribute('aria-expanded', 'true');
      }
      if (this.explorerTab === 'photos') {
        this.setExplorerTab('parts');
      } else {
        this.setExplorerTab('photos');
        this.selectRealPhoto(this.activeRealPhotoIndex);
      }
    });

    // Close contextual info card & clear active hotspot / step-info / photo state
    const syncAssemblyInfoBtn = (open: boolean) => {
      const btn = document.getElementById('btn-assembly-step-info');
      if (!btn) return;
      btn.setAttribute('aria-pressed', String(open));
      btn.classList.toggle('primary', open);
    };

    document.getElementById('btn-close-info')?.addEventListener('click', () => {
      const card = document.getElementById('context-info-card');
      card?.classList.add('hidden');
      card?.removeAttribute('data-card-mode');
      syncAssemblyInfoBtn(false);
      this.hotspotPinEls.forEach((el) => el.classList.remove('active'));
      document.querySelectorAll<HTMLButtonElement>('[data-hotspot-dock]').forEach((btn) => {
        btn.classList.remove('active');
      });
      document.querySelectorAll<HTMLButtonElement>('[data-explorer-photo]').forEach((btn) => {
        btn.classList.remove('active');
      });
    });

    document.getElementById('btn-assembly-step-info')?.addEventListener('click', () => {
      const card = document.getElementById('context-info-card');
      if (!card) return;
      const willOpen = card.classList.contains('hidden');
      card.classList.toggle('hidden', !willOpen);
      syncAssemblyInfoBtn(willOpen);
    });

    // Auto-Rotate Toggles (Synced & strictly restricted to Showroom & Assembly tabs)
    const toggleAutoRotate = () => {
      this.autoRotate = !this.autoRotate;
      this.syncAutoRotateState();
    };
    document.getElementById('btn-auto-rotate')?.addEventListener('click', toggleAutoRotate);
    document.getElementById('btn-assembly-auto-rotate')?.addEventListener('click', toggleAutoRotate);
    this.syncAutoRotateState();

    const lidarTierBtn = document.getElementById('btn-toggle-lidar-tier')!;
    lidarTierBtn.addEventListener('click', () => {
      this.lidarTierVisible = !this.lidarTierVisible;
      this.jetbot.groups.rplidarAssy.visible = this.lidarTierVisible;
      lidarTierBtn.setAttribute('aria-pressed', String(this.lidarTierVisible));
      lidarTierBtn.textContent = `Tầng Lidar: ${this.lidarTierVisible ? 'HIỆN' : 'ẨN (Lộ mạch)'}`;
      lidarTierBtn.classList.toggle('primary', !this.lidarTierVisible);
    });

    document.getElementById('btn-reset-camera')?.addEventListener('click', () => {
      this.flyCameraTo([-2.35, 1.85, 2.55], [0, 0.78, 0]);
    });

    // 3. Mode 2: Exploded View Slider & 7-Step Assembly Wizard
    const explodedSlider = document.getElementById('exploded-slider') as HTMLInputElement;
    const explodedLabel = document.getElementById('exploded-percent-label')!;
    explodedSlider.addEventListener('input', () => {
      const val = Number(explodedSlider.value);
      explodedLabel.textContent = `${val}%`;
      this.targetExplodedFactor = val / 100;
    });

    document.querySelectorAll<HTMLButtonElement>('[data-explode-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const pct = Number(btn.getAttribute('data-explode-preset'));
        explodedSlider.value = String(pct);
        explodedLabel.textContent = `${pct}%`;
        this.targetExplodedFactor = pct / 100;
      });
    });

    const stepDotsContainer = document.getElementById('step-dots-container')!;
    for (let s = 1; s <= 7; s++) {
      const stepSpec = ASSEMBLY_STEPS.find((item) => item.step === s);
      const sBtn = document.createElement('button');
      sBtn.type = 'button';
      sBtn.className = 'step-pill-btn';
      sBtn.setAttribute('data-step-btn', String(s));
      sBtn.textContent = `Bước ${s}`;
      sBtn.title = stepSpec ? stepSpec.title : `Bước lắp đặt ${s}`;
      sBtn.setAttribute('aria-label', stepSpec ? stepSpec.title : `Bước lắp đặt ${s}`);
      sBtn.addEventListener('click', () => {
        this.stopAutoAssembly();
        this.setAssemblyStep(s);
      });
      stepDotsContainer.appendChild(sBtn);
    }

    document.getElementById('btn-assembly-auto-play')?.addEventListener('click', () => {
      this.toggleAutoAssembly();
    });
    document.getElementById('btn-step-prev')?.addEventListener('click', () => {
      this.stopAutoAssembly();
      this.setAssemblyStep(Math.max(1, this.activeAssemblyStep - 1));
    });
    document.getElementById('btn-step-next')?.addEventListener('click', () => {
      this.stopAutoAssembly();
      this.setAssemblyStep(Math.min(7, this.activeAssemblyStep + 1));
    });

    // 4. Mode 3: Driving, Gamepad & Lidar Simulator Controls
    this.initDrivingControls();

    // 5. Unified Collapsible Bottom Dock (inline collapse button + restore pill)
    document.getElementById('btn-toggle-dock')?.addEventListener('click', () => {
      this.setDockCollapsed(true);
    });
    document.getElementById('btn-expand-dock-pill')?.addEventListener('click', () => {
      this.setDockCollapsed(false);
    });

    // 6. Real Hardware Photo Gallery Modal
    this.initPhotoGallery();

    // 9. Mode 05 Controls, Shared Code Drawer & Full HUD Toggle
    this.initAprilTagAndCodeUI();
  }

  private setDockCollapsed(collapsed: boolean): void {
    const dockWrapper = document.getElementById('bottom-dock-wrapper');
    const dockToggleBtn = document.getElementById('btn-toggle-dock');
    const expandPill = document.getElementById('btn-expand-dock-pill');
    if (!dockWrapper) return;
    dockWrapper.classList.toggle('collapsed', collapsed);
    dockToggleBtn?.setAttribute('aria-expanded', String(!collapsed));
    expandPill?.setAttribute('aria-expanded', String(!collapsed));
    expandPill?.classList.toggle('hidden', !collapsed);
  }

  private syncAutoRotateState(): void {
    const canAutoRotate = this.mode === 'showroom' || this.mode === 'assembly';
    this.controls.autoRotate = this.autoRotate && canAutoRotate && !isSoftwareGl;
    this.controls.autoRotateSpeed = 2.0;

    for (const btnId of ['btn-auto-rotate', 'btn-assembly-auto-rotate']) {
      const btn = document.getElementById(btnId);
      if (!btn) continue;
      btn.setAttribute('aria-pressed', String(this.autoRotate));
      btn.textContent = `Tự động xoay: ${this.autoRotate ? 'BẬT' : 'TẮT'}`;
      btn.classList.toggle('primary', this.autoRotate);
    }
  }

  private toggleFullHud(force?: boolean): void {
    this.fullHudHidden = force !== undefined ? force : !this.fullHudHidden;
    document.body.classList.toggle('hud-hidden', this.fullHudHidden);
    document
      .getElementById('btn-show-hud-corner')
      ?.classList.toggle('hidden', !this.fullHudHidden);
  }

  private initAprilTagAndCodeUI(): void {
    // Full HUD Hide/Show buttons
    document
      .getElementById('btn-toggle-full-hud')
      ?.addEventListener('click', () => this.toggleFullHud(true));
    document
      .getElementById('btn-maze-hide-hud')
      ?.addEventListener('click', () => this.toggleFullHud(true));
    document
      .getElementById('btn-show-hud-corner')
      ?.addEventListener('click', () => this.toggleFullHud(false));

    // Mode 05 Maze Run Controls
    document.getElementById('btn-maze-run-1')?.addEventListener('click', () => {
      this.startMazeRuns(1);
    });
    document.getElementById('btn-maze-run-3')?.addEventListener('click', () => {
      this.startMazeRuns(3);
    });
    document.getElementById('btn-maze-stop')?.addEventListener('click', () => {
      this.mazeNavigator.stop();
      this.codeExecutor.stop('Đã dừng');
      this.updateAprilTagHudDom();
    });
    document.getElementById('btn-maze-add-obs')?.addEventListener('click', () => {
      // Spawn a realistic crate 0.55 m ahead of the robot (or inside room) for instant obstacle testing
      const dist = 0.55;
      const ox = Math.max(
        -ROOM_HALF_M + 0.25,
        Math.min(ROOM_HALF_M - 0.25, this.pose.x + Math.sin(this.pose.heading) * dist)
      );
      const oz = Math.max(
        -ROOM_HALF_M + 0.25,
        Math.min(ROOM_HALF_M - 0.25, this.pose.z + Math.cos(this.pose.heading) * dist)
      );
      const kind = this.mazeScene.obstacles.length % 2 === 0 ? 'box' : 'cylinder';
      this.mazeScene.addPhysicalObstacle(ox, oz, kind);
    });
    document.getElementById('btn-maze-reset')?.addEventListener('click', () => {
      this.mazeNavigator.stop();
      this.codeExecutor.stop('Đã đặt lại phòng');
      this.codeExecutor.clearTrail();
      this.mazeScene.resetLayout();
      this.resetPoseToMazeStart();
      this.updateAprilTagHudDom();
    });

    // Live Maze Theme Switcher (Phòng TN ↔ Lớp học ↔ Phòng ngủ)
    const setMazeThemeUI = (theme: MazeTheme) => {
      this.mazeScene.setTheme(theme);
      document
        .querySelectorAll<HTMLButtonElement>('[data-maze-theme]')
        .forEach((btn) => {
          const active = btn.getAttribute('data-maze-theme') === theme;
          btn.classList.toggle('active', active);
          btn.setAttribute('aria-pressed', String(active));
        });
      if (this.mode === 'apriltag') {
        this.applySceneLightingForMode('apriltag');
        this.updateAprilTagHudDom();
      }
    };
    document
      .querySelectorAll<HTMLButtonElement>('[data-maze-theme]')
      .forEach((btn) => {
        btn.addEventListener('click', () => {
          const t = btn.getAttribute('data-maze-theme') as MazeTheme;
          if (t === 'lab' || t === 'classroom' || t === 'bedroom') setMazeThemeUI(t);
        });
      });

    // Shared Code-to-Trajectory Drawer (Modes 03 & 05)
    const codePanel = document.getElementById('code-drawer-panel')!;
    const codeInput = document.getElementById('bot-code-input') as HTMLTextAreaElement;
    const codeError = document.getElementById('bot-code-error')!;
    const codeStatus = document.getElementById('bot-code-status')!;
    const collapseBtn = document.getElementById('btn-code-collapse')!;

    collapseBtn.addEventListener('click', () => {
      const collapsed = codePanel.classList.toggle('collapsed');
      collapseBtn.textContent = collapsed ? '+' : '−';
    });

    const clearCodeError = () => {
      codeError.hidden = true;
      codeError.textContent = '';
      codeInput.removeAttribute('aria-invalid');
    };
    codeInput.addEventListener('input', clearCodeError);

    for (const [id, source, label] of [
      ['square', CODE_PRESET_SQUARE, 'Hình vuông'],
      ['triangle', CODE_PRESET_TRIANGLE, 'Hình tam giác'],
      ['star', CODE_PRESET_STAR, 'Ngôi sao'],
      ['hand', CODE_PRESET_HAND_GESTURE, 'Cử chỉ tay'],
    ]) {
      document.getElementById(`btn-code-preset-${id}`)?.addEventListener('click', () => {
        codeInput.value = source;
        clearCodeError();
        codeStatus.classList.remove('error');
        codeStatus.textContent = `Đã nạp mẫu ${label}`;
      });
    }

    document.getElementById('btn-code-run')?.addEventListener('click', () => {
      this.runBotCodeFromText(codeInput.value);
    });

    document.getElementById('btn-code-stop')?.addEventListener('click', () => {
      this.codeExecutor.stop('Đã dừng bởi người dùng');
      codeStatus.classList.remove('error');
      codeStatus.textContent = 'Đã dừng';
    });

    document.getElementById('btn-code-clear')?.addEventListener('click', () => {
      this.codeExecutor.clearTrail();
      codeStatus.classList.remove('error');
      codeStatus.textContent = 'Đã xóa nét vẽ trên sàn';
    });
  }

  private resetPoseToMazeStart(): void {
    this.heldKeys.clear();
    this.virtualDrive.throttle = 0;
    this.virtualDrive.steering = 0;
    this.pose = {
      x: MAZE_START_POSE.x,
      z: MAZE_START_POSE.z,
      heading: MAZE_START_POSE.heading,
      leftWheelAngle: 0,
      rightWheelAngle: 0,
      casterSwivelAngle: 0,
      casterRollAngle: 0,
      leftRpm: 0,
      rightRpm: 0,
      linearVelocity: 0,
      angularVelocity: 0,
    };
    this.updateRobotTransform();
  }

  private startMazeRuns(totalRuns: 1 | 3): void {
    this.codeExecutor.stop();
    this.resetPoseToMazeStart();
    this.mazeNavigator.startRun(totalRuns);
    this.updateAprilTagHudDom();
  }

  private runBotCodeFromText(source: string): { ok: boolean; error?: string } {
    const codeStatus = document.getElementById('bot-code-status');
    const codeError = document.getElementById('bot-code-error');
    const codeInput = document.getElementById('bot-code-input');
    const parsed = parseBotCode(source);
    if (!parsed.ok) {
      if (codeError) {
        codeError.hidden = false;
        codeError.textContent = parsed.error ?? 'Lỗi cú pháp';
      }
      codeInput?.setAttribute('aria-invalid', 'true');
      return { ok: false, error: parsed.error };
    }
    if (codeError) {
      codeError.hidden = true;
      codeError.textContent = '';
    }
    codeInput?.removeAttribute('aria-invalid');

    const activeMode: 'simulator' | 'apriltag' =
      this.mode === 'apriltag' ? 'apriltag' : 'simulator';

    if (activeMode === 'apriltag') {
      this.mazeNavigator.stop();
    } else {
      this.autopilotEnabled = false;
      this.syncAutopilotBtn();
      if (this.mode === 'hand') {
        this.handEstopLatched = false;
        this.setControlPriority('code');
      }
    }

    this.codeExecutor.start(parsed.commands, this.pose, activeMode);
    if (codeStatus) {
      codeStatus.classList.remove('error');
      codeStatus.textContent = `Đang chạy ${parsed.commands.length} bước...`;
    }
    return { ok: true };
  }

  private initDrivingControls(): void {
    // Keyboard WASD + Arrow keys + H (HUD) + Q/E (rotate selected AprilTag)
    window.addEventListener('keydown', (e) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'TEXTAREA' ||
          target.tagName === 'INPUT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.key === 'h' || e.key === 'H') {
        this.toggleFullHud();
        return;
      }
      if (this.mode === 'simulator') {
        if (e.key === '1') { this.setSimCameraPreset('cam1'); return; }
        if (e.key === '2') { this.setSimCameraPreset('cam2'); return; }
        if (e.key === '3') { this.setSimCameraPreset('cam3'); return; }
        if (e.key === '4') { this.setSimCameraPreset('cam4'); return; }
        if (e.key === '5') { this.setSimCameraPreset('quad'); return; }
        if (this.selectedSimObstacle) {
          if (e.key === 'r' || e.key === 'R' || e.key === 'q' || e.key === 'Q' || e.key === 'e' || e.key === 'E') {
            this.rotateSelectedSimObstacle();
            return;
          }
          if (e.key === 'Delete' || e.key === 'Backspace') {
            e.preventDefault();
            this.deleteSelectedSimObstacle();
            return;
          }
        }
      }
      if (this.mode === 'apriltag' && this.selectedTagBoard) {
        if (e.key === 'q' || e.key === 'Q') {
          this.selectedTagBoard.group.rotation.y += Math.PI / 12;
          return;
        }
        if (e.key === 'e' || e.key === 'E') {
          this.selectedTagBoard.group.rotation.y -= Math.PI / 12;
          return;
        }
      }
      this.heldKeys.add(e.key.toLowerCase());
    });
    window.addEventListener('keyup', (e) => {
      this.heldKeys.delete(e.key.toLowerCase());
    });
    window.addEventListener('blur', () => {
      this.heldKeys.clear();
      this.virtualDrive.throttle = 0;
      this.virtualDrive.steering = 0;
    });

    // Virtual Gamepad D-Pad hold buttons
    document.querySelectorAll<HTMLButtonElement>('[data-drive-dir]').forEach((btn) => {
      const dir = btn.getAttribute('data-drive-dir');
      const startHold = () => {
        btn.classList.add('active');
        this.autopilotEnabled = false;
        this.syncAutopilotBtn();
        if (dir === 'forward') this.virtualDrive.throttle = 1;
        if (dir === 'backward') this.virtualDrive.throttle = -1;
        if (dir === 'left') this.virtualDrive.steering = -1;
        if (dir === 'right') this.virtualDrive.steering = 1;
      };
      const endHold = () => {
        btn.classList.remove('active');
        if (dir === 'forward' || dir === 'backward') this.virtualDrive.throttle = 0;
        if (dir === 'left' || dir === 'right') this.virtualDrive.steering = 0;
      };
      btn.addEventListener('pointerdown', startHold);
      btn.addEventListener('pointerup', endHold);
      btn.addEventListener('pointerleave', endHold);
    });

    // Draggable Left & Right Analog Sticks on Waveshare Gamepad
    this.setupDraggableStick('stick-left-well', 'stick-left-cap', (dx, dy) => {
      this.virtualDrive.throttle = -dy;
      if (Math.abs(dx) > 0.2) this.virtualDrive.steering = dx;
    });
    this.setupDraggableStick('stick-right-well', 'stick-right-cap', (dx) => {
      this.virtualDrive.steering = dx;
    });

    // ABXY & Shoulder Buttons
    document.querySelectorAll<HTMLButtonElement>('[data-gp-action]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const act = btn.getAttribute('data-gp-action');
        if (act === 'a') {
          this.toggleAutopilot();
        } else if (act === 'b') {
          this.autopilotEnabled = false;
          this.syncAutopilotBtn();
          this.virtualDrive.throttle = 0;
          this.virtualDrive.steering = 0;
        } else if (act === 'x') {
          document.getElementById('btn-toggle-lidar-scan')?.click();
        } else if (act === 'y') {
          this.spawnRandomWarehouseObstacle('random');
        }
      });
    });

    document.querySelectorAll<HTMLButtonElement>('[data-gp-btn]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const code = btn.getAttribute('data-gp-btn');
        if (code === 'R2') {
          this.virtualDrive.speedMultiplier =
            this.virtualDrive.speedMultiplier === 1.6 ? 1.0 : 1.6;
          btn.classList.toggle('active', this.virtualDrive.speedMultiplier > 1);
        } else if (code === 'L2') {
          this.virtualDrive.speedMultiplier =
            this.virtualDrive.speedMultiplier === 0.55 ? 1.0 : 0.55;
          btn.classList.toggle('active', this.virtualDrive.speedMultiplier < 1);
        } else if (code === 'R1') {
          document.getElementById('btn-toggle-lidar-scan')?.click();
        }
      });
    });

    document.querySelectorAll<HTMLButtonElement>('[data-gp-sys]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sys = btn.getAttribute('data-gp-sys');
        if (sys === 'home') {
          document.getElementById('btn-reset-pose')?.click();
        } else if (sys === 'start') {
          this.toggleAutopilot();
        } else if (sys === 'select') {
          this.flyCameraTo([0, 8.5, -6.5], [this.pose.x, 0.5, this.pose.z]);
        }
      });
    });

    // Simulator Dock Buttons
    const lidarScanBtn = document.getElementById('btn-toggle-lidar-scan')!;
    lidarScanBtn.addEventListener('click', () => {
      this.lidarScanEnabled = !this.lidarScanEnabled;
      lidarScanBtn.setAttribute('aria-pressed', String(this.lidarScanEnabled));
      lidarScanBtn.textContent = `Tia laser Lidar 360°: ${this.lidarScanEnabled ? 'BẬT' : 'TẮT'}`;
      lidarScanBtn.classList.toggle('primary', this.lidarScanEnabled);
      this.setLidarVisualsVisible(
        (this.mode === 'simulator' || this.mode === 'hand') && this.lidarScanEnabled && this.powerOn
      );
    });

    document.getElementById('btn-toggle-autopilot')?.addEventListener('click', () => {
      this.toggleAutopilot();
    });

    const addObstacleBtn = document.getElementById('btn-add-obstacle');
    const addObstacleCaret = document.getElementById('btn-add-obstacle-caret');
    const addObstacleMenu = document.getElementById('add-obstacle-menu');

    // Main split button: spawns the currently selected type immediately on every click
    addObstacleBtn?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.spawnRandomWarehouseObstacle(this.selectedSpawnKind);
    });

    // Caret button: opens/closes the 4-option selector menu
    addObstacleCaret?.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = addObstacleMenu?.classList.contains('hidden') ?? false;
      this.setAddObstacleMenuOpen(willOpen);
    });

    // Menu options: switch active kind AND spawn right away while keeping menu open for rapid multi-spawn
    addObstacleMenu?.querySelectorAll<HTMLButtonElement>('[data-spawn-kind]').forEach((item) => {
      item.addEventListener('click', (e) => {
        e.stopPropagation();
        const kind = (item.getAttribute('data-spawn-kind') ?? 'random') as
          | WarehouseObstacleKind
          | 'random';
        this.setSelectedSpawnKind(kind);
        this.spawnRandomWarehouseObstacle(kind);
      });
    });

    document.addEventListener('pointerdown', (e) => {
      if (!addObstacleMenu || addObstacleMenu.classList.contains('hidden')) return;
      const target = e.target as Node | null;
      if (
        target &&
        (addObstacleMenu.contains(target) ||
          addObstacleBtn?.contains(target) ||
          addObstacleCaret?.contains(target))
      ) {
        return;
      }
      this.setAddObstacleMenuOpen(false);
    });

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.setAddObstacleMenuOpen(false);
      }
    });

    document.getElementById('btn-clear-obstacles')?.addEventListener('click', () => {
      this.clearCustomObstacles();
    });

    // Guide Flags Toggle (Cờ chỉ dẫn)
    const flagsBtn = document.getElementById('btn-toggle-guide-flags');
    flagsBtn?.addEventListener('click', () => {
      this.guideFlagsVisible = !this.guideFlagsVisible;
      flagsBtn.setAttribute('aria-pressed', String(this.guideFlagsVisible));
      flagsBtn.textContent = `Cờ chỉ dẫn: ${this.guideFlagsVisible ? 'BẬT' : 'TẮT'}`;
      flagsBtn.classList.toggle('primary', this.guideFlagsVisible);
      if (this.guideFlagsGroup) {
        this.guideFlagsGroup.visible =
          (this.mode === 'simulator' || this.mode === 'hand') && this.guideFlagsVisible;
      }
    });

    // Obstacle Customizer Popover Wiring
    const customizerPanel = document.getElementById('sim-obstacle-customizer');
    const customizerToggleBtn = document.getElementById('btn-toggle-obs-customizer');
    const setCustomizerOpen = (open: boolean) => {
      customizerPanel?.classList.toggle('hidden', !open);
      customizerToggleBtn?.setAttribute('aria-pressed', String(open));
      customizerToggleBtn?.classList.toggle('primary', open);
      if (open) this.syncObstacleCustomizerUI();
    };
    customizerToggleBtn?.addEventListener('click', () => {
      const willOpen = customizerPanel?.classList.contains('hidden') ?? false;
      setCustomizerOpen(willOpen);
    });
    document.getElementById('btn-close-obs-customizer')?.addEventListener('click', () => {
      setCustomizerOpen(false);
    });

    const kindSel = document.getElementById('obs-kind-select') as HTMLSelectElement | null;
    const wSlider = document.getElementById('obs-width-slider') as HTMLInputElement | null;
    const dSlider = document.getElementById('obs-depth-slider') as HTMLInputElement | null;
    const hSlider = document.getElementById('obs-height-slider') as HTMLInputElement | null;
    const wVal = document.getElementById('obs-width-val');
    const dVal = document.getElementById('obs-depth-val');
    const hVal = document.getElementById('obs-height-val');

    const syncSliderReadouts = () => {
      if (wVal && wSlider) wVal.textContent = Number(wSlider.value).toFixed(1);
      if (dVal && dSlider) dVal.textContent = Number(dSlider.value).toFixed(1);
      if (hVal && hSlider) hVal.textContent = Number(hSlider.value).toFixed(1);
    };
    wSlider?.addEventListener('input', syncSliderReadouts);
    dSlider?.addEventListener('input', syncSliderReadouts);
    hSlider?.addEventListener('input', syncSliderReadouts);

    document.querySelectorAll<HTMLButtonElement>('.obs-swatch-btn').forEach((sw) => {
      sw.addEventListener('click', () => {
        document.querySelectorAll<HTMLButtonElement>('.obs-swatch-btn').forEach((b) => {
          b.classList.remove('active');
        });
        sw.classList.add('active');
        const v = sw.getAttribute('data-obs-color') ?? 'default';
        this.customObsColor = v === 'default' ? undefined : Number(v);
      });
    });

    document.getElementById('btn-obs-apply-new')?.addEventListener('click', () => {
      const kind = (kindSel?.value ?? 'pallet') as WarehouseObstacleKind;
      const w = Number(wSlider?.value ?? 1.4);
      const d = Number(dSlider?.value ?? 1.4);
      const h = Number(hSlider?.value ?? 1.4);
      const innerHalf = ARENA_WALL_CENTER - ARENA_WALL_THICKNESS / 2 - 1.2;
      const dist = 3.2;
      const fx = Math.max(
        -innerHalf,
        Math.min(innerHalf, this.pose.x + Math.sin(this.pose.heading) * dist)
      );
      const fz = Math.max(
        -innerHalf,
        Math.min(innerHalf, this.pose.z + Math.cos(this.pose.heading) * dist)
      );
      this.spawnObstacle(
        Number(fx.toFixed(2)),
        Number(fz.toFixed(2)),
        w,
        d,
        h,
        this.customObsColor ?? 0xeab308,
        kind,
        this.customObsColor
      );
    });

    document.getElementById('btn-obs-update-sel')?.addEventListener('click', () => {
      if (!this.selectedSimObstacle) return;
      const kind = (kindSel?.value ?? 'pallet') as WarehouseObstacleKind;
      const w = Number(wSlider?.value ?? 1.4);
      const d = Number(dSlider?.value ?? 1.4);
      const h = Number(hSlider?.value ?? 1.4);
      this.replaceSelectedSimObstacle(kind, w, d, h, this.customObsColor);
    });

    document.getElementById('btn-obs-delete-sel')?.addEventListener('click', () => {
      this.deleteSelectedSimObstacle();
    });

    document.getElementById('btn-reset-pose')?.addEventListener('click', () => {
      this.arenaAutopilot.reset();
      this.pose.x = 0;
      this.pose.z = 0;
      this.pose.heading = 0;
      this.pose.leftRpm = 0;
      this.pose.rightRpm = 0;
      this.pose.linearVelocity = 0;
      this.pose.angularVelocity = 0;
      this.updateRobotTransform();
      if (this.simCameraPreset !== 'quad') {
        this.setSimCameraPreset(this.simCameraPreset, true);
      }
    });

    // Mode 3 Camera Preset Switcher (CAM 1-4 & Quad View)
    document.querySelectorAll<HTMLButtonElement>('[data-sim-cam]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const preset = btn.getAttribute('data-sim-cam') as SimCameraPreset | null;
        if (preset) this.setSimCameraPreset(preset, true);
      });
    });

    // Mode 5: Camera Hand Gesture Control UI
    this.initHandGestureUI();
    window.addEventListener('beforeunload', () => this.handService.dispose());
  }

  private setSimCameraPreset(preset: SimCameraPreset, animate = true): void {
    this.simCameraPreset = preset;
    document.querySelectorAll<HTMLButtonElement>('[data-sim-cam]').forEach((btn) => {
      btn.classList.toggle('primary', btn.getAttribute('data-sim-cam') === preset);
    });
    const quadOverlay = document.getElementById('quad-cam-overlay');
    quadOverlay?.classList.toggle('hidden', this.mode !== 'simulator' || preset !== 'quad');

    if (this.mode !== 'simulator' || preset === 'quad') return;

    const targetPos: Record<Exclude<SimCameraPreset, 'quad'>, [number, number, number]> = {
      cam1: [16.5, 13.8, 16.5],
      cam2: [0, 30.5, 0.01],
      cam3: [0, 4.3, -17.5],
      cam4: [
        this.pose.x - Math.sin(this.pose.heading) * 4.8,
        2.6,
        this.pose.z - Math.cos(this.pose.heading) * 4.8,
      ],
    };
    const lookTarget: Record<Exclude<SimCameraPreset, 'quad'>, [number, number, number]> = {
      cam1: [0, 0.4, 0],
      cam2: [0, 0, 0],
      cam3: [0, 1.0, 1.5],
      cam4: [
        this.pose.x + Math.sin(this.pose.heading) * 2.2,
        0.85,
        this.pose.z + Math.cos(this.pose.heading) * 2.2,
      ],
    };

    if (animate) {
      this.flyCameraTo(targetPos[preset], lookTarget[preset]);
    } else {
      gsap.killTweensOf(this.camera.position);
      gsap.killTweensOf(this.controls.target);
      this.camera.position.set(...targetPos[preset]);
      this.controls.target.set(...lookTarget[preset]);
      this.controls.update();
    }
  }

  private applySceneLightingForMode(mode: AppMode): void {
    const contactMat = this.contactShadow.material as THREE.MeshBasicMaterial;

    if (mode === 'simulator' || mode === 'hand') {
      // Bright daylight proving-ground lighting covering entire 28x28 arena
      this.scene.background = new THREE.Color(0xeaf0f6);
      this.scene.fog = new THREE.FogExp2(0xeaf0f6, 0.0085);
      this.hemiLight.color.setHex(0xffffff);
      this.hemiLight.groundColor.setHex(0xcbd5e1);
      this.hemiLight.intensity = 1.55;

      this.keyLight.color.setHex(0xfffdf5);
      this.keyLight.intensity = 2.1;
      this.keyLight.position.set(12, 22, 10);
      const sd = 18;
      this.keyLight.shadow.camera.left = -sd;
      this.keyLight.shadow.camera.right = sd;
      this.keyLight.shadow.camera.top = sd;
      this.keyLight.shadow.camera.bottom = -sd;
      this.keyLight.shadow.camera.far = 48;
      this.keyLight.shadow.camera.updateProjectionMatrix();

      this.fillLight.color.setHex(0xdbeafe);
      this.fillLight.intensity = 0.9;
      this.fillLight.position.set(-10, 12, -9);

      this.rimLight.color.setHex(0xfde68a);
      this.rimLight.intensity = 0.4;

      contactMat.opacity = 0.36;
      this.controls.maxDistance = 42;
    } else if (mode === 'apriltag') {
      const theme = this.mazeScene?.getTheme() ?? 'lab';
      if (theme === 'classroom') {
        this.scene.background = new THREE.Color(0xefe8d8);
        this.scene.fog = new THREE.FogExp2(0xefe8d8, 0.02);
        this.hemiLight.color.setHex(0xfffdf6);
        this.hemiLight.groundColor.setHex(0xb8ab96);
        this.hemiLight.intensity = 1.62;
        this.keyLight.color.setHex(0xfff4d6);
        this.keyLight.intensity = 2.05;
        this.keyLight.position.set(5.2, 8.0, 4.8);
        this.fillLight.color.setHex(0xe0f2fe);
        this.fillLight.intensity = 0.85;
        this.fillLight.position.set(-5.0, 4.2, -3.5);
        this.rimLight.color.setHex(0xfde68a);
        this.rimLight.intensity = 0.42;
        contactMat.opacity = 0.34;
      } else if (theme === 'bedroom') {
        this.scene.background = new THREE.Color(0xede3d2);
        this.scene.fog = new THREE.FogExp2(0xede3d2, 0.022);
        this.hemiLight.color.setHex(0xfff7ed);
        this.hemiLight.groundColor.setHex(0xbfa992);
        this.hemiLight.intensity = 1.55;
        this.keyLight.color.setHex(0xffe9c2);
        this.keyLight.intensity = 1.95;
        this.keyLight.position.set(4.5, 7.6, 5.2);
        this.fillLight.color.setHex(0xfef3c7);
        this.fillLight.intensity = 0.82;
        this.fillLight.position.set(-4.8, 4.0, -3.2);
        this.rimLight.color.setHex(0xfcd34d);
        this.rimLight.intensity = 0.48;
        contactMat.opacity = 0.32;
      } else {
        this.scene.background = new THREE.Color(0xdbe4ee);
        this.scene.fog = new THREE.FogExp2(0xdbe4ee, 0.022);
        this.hemiLight.color.setHex(0xffffff);
        this.hemiLight.groundColor.setHex(0x9fb0c2);
        this.hemiLight.intensity = 1.65;
        this.keyLight.color.setHex(0xfffdf5);
        this.keyLight.intensity = 2.05;
        this.keyLight.position.set(4.8, 8.2, 5.2);
        this.fillLight.color.setHex(0xdbeafe);
        this.fillLight.intensity = 0.95;
        this.fillLight.position.set(-5.0, 4.5, -3.5);
        this.rimLight.color.setHex(0xfde68a);
        this.rimLight.intensity = 0.5;
        contactMat.opacity = 0.38;
      }
      this.keyLight.shadow.camera.left = -6;
      this.keyLight.shadow.camera.right = 6;
      this.keyLight.shadow.camera.top = 6;
      this.keyLight.shadow.camera.bottom = -6;
      this.keyLight.shadow.camera.far = 25;
      this.keyLight.shadow.camera.updateProjectionMatrix();
    } else {
      // Bright White & Gold Studio Lighting for Showroom & Assembly
      this.scene.background = new THREE.Color(0xf2f4f7);
      this.scene.fog = new THREE.FogExp2(0xf2f4f7, 0.03);
      this.hemiLight.color.setHex(0xffffff);
      this.hemiLight.groundColor.setHex(0xd6dce5);
      this.hemiLight.intensity = 1.5;
      this.keyLight.color.setHex(0xfffdf6);
      this.keyLight.intensity = 2.25;
      this.keyLight.position.set(4.2, 6.8, 4.6);
      this.keyLight.shadow.camera.left = -6;
      this.keyLight.shadow.camera.right = 6;
      this.keyLight.shadow.camera.top = 6;
      this.keyLight.shadow.camera.bottom = -6;
      this.keyLight.shadow.camera.far = 25;
      this.keyLight.shadow.camera.updateProjectionMatrix();
      this.fillLight.color.setHex(0xdbeafe);
      this.fillLight.intensity = 0.95;
      this.fillLight.position.set(-5.0, 3.2, -3.2);
      this.rimLight.color.setHex(0xfacc15);
      this.rimLight.intensity = 0.72;
      contactMat.opacity = 0.28;
      this.controls.maxDistance = 18;
    }
  }

  private setupDraggableStick(
    wellId: string,
    capId: string,
    onMove: (dx: number, dy: number) => void
  ): void {
    const well = document.getElementById(wellId);
    const cap = document.getElementById(capId);
    if (!well || !cap) return;

    let dragging = false;
    const maxRadius = 14;

    const updateStick = (clientX: number, clientY: number) => {
      const rect = well.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      let dx = clientX - cx;
      let dy = clientY - cy;
      const dist = Math.hypot(dx, dy);
      if (dist > maxRadius) {
        dx = (dx / dist) * maxRadius;
        dy = (dy / dist) * maxRadius;
      }
      cap.style.transform = `translate(${dx}px, ${dy}px)`;
      onMove(dx / maxRadius, dy / maxRadius);
    };

    well.addEventListener('pointerdown', (e) => {
      dragging = true;
      well.setPointerCapture(e.pointerId);
      updateStick(e.clientX, e.clientY);
    });
    well.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      updateStick(e.clientX, e.clientY);
    });
    const resetStick = () => {
      dragging = false;
      cap.style.transform = 'translate(0px, 0px)';
      onMove(0, 0);
    };
    well.addEventListener('pointerup', resetStick);
    well.addEventListener('pointercancel', resetStick);
  }

  private toggleAutopilot(): void {
    this.autopilotEnabled = !this.autopilotEnabled;
    this.syncAutopilotBtn();
  }

  private syncAutopilotBtn(): void {
    this.arenaAutopilot.reset();
    const btn = document.getElementById('btn-toggle-autopilot');
    if (!btn) return;
    btn.setAttribute('aria-pressed', String(this.autopilotEnabled));
    btn.textContent = `Tự hành tránh vật cản: ${this.autopilotEnabled ? 'BẬT' : 'TẮT'}`;
    btn.classList.toggle('primary', this.autopilotEnabled);
  }

  private setExplorerTab(tab: 'parts' | 'photos'): void {
    this.explorerTab = tab;
    const isPhotos = tab === 'photos';

    document.querySelectorAll<HTMLButtonElement>('[data-explorer-tab]').forEach((btn) => {
      const active = btn.getAttribute('data-explorer-tab') === tab;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });

    document.getElementById('hotspot-buttons-container')?.classList.toggle('hidden', isPhotos);
    document.getElementById('explorer-photos-container')?.classList.toggle('hidden', !isPhotos);

    const countPill = document.getElementById('explorer-count-pill');
    const sub = document.getElementById('explorer-subtitle');
    if (countPill) {
      countPill.textContent = isPhotos ? `${REAL_PHOTO_GALLERY.length} ảnh` : `${JETBOT_HOTSPOTS.length} cụm`;
    }
    if (sub) {
      sub.textContent = isPhotos
        ? 'Ảnh chụp thực tế & bản vẽ đối chiếu trực tiếp'
        : 'Chọn linh kiện để xem cận cảnh & thông số';
    }

    const dockBtn = document.getElementById('btn-dock-real-photos');
    if (dockBtn) {
      dockBtn.setAttribute('aria-pressed', String(isPhotos));
      dockBtn.classList.toggle('primary', isPhotos);
      dockBtn.textContent = `Ảnh thực tế (${REAL_PHOTO_GALLERY.length})`;
    }
  }

  private selectRealPhoto(index: number): void {
    const total = REAL_PHOTO_GALLERY.length;
    if (total === 0) return;
    const safeIdx = ((index % total) + total) % total;
    this.activeRealPhotoIndex = safeIdx;
    const item = REAL_PHOTO_GALLERY[safeIdx];

    this.hotspotPinEls.forEach((el) => el.classList.remove('active'));
    document.querySelectorAll<HTMLButtonElement>('[data-hotspot-dock]').forEach((btn) => {
      btn.classList.remove('active');
    });
    document.querySelectorAll<HTMLButtonElement>('[data-explorer-photo]').forEach((btn) => {
      btn.classList.toggle('active', Number(btn.getAttribute('data-explorer-photo')) === safeIdx);
    });

    const card = document.getElementById('context-info-card');
    if (!card) return;
    card.setAttribute('data-card-mode', 'photo');
    document.getElementById('info-code')!.textContent = `ẢNH THỰC TẾ ${String(safeIdx + 1).padStart(2, '0')} / ${String(total).padStart(2, '0')}`;
    document.getElementById('info-title')!.textContent = item.title;
    document.getElementById('info-subtitle')!.textContent = 'Đối chiếu phần cứng Waveshare JetBot ROS AI Kit';
    document.getElementById('info-desc')!.textContent = item.caption;

    const img = document.getElementById('info-image') as HTMLImageElement;
    img.src = item.src;
    img.alt = item.title;

    document.getElementById('info-photo-actions')?.classList.remove('hidden');
    card.classList.remove('hidden');
  }

  private initPhotoGallery(): void {
    const modal = document.getElementById('photo-gallery-modal') as HTMLDialogElement;
    const openBtns = [
      document.getElementById('btn-photo-gallery'),
      document.getElementById('btn-open-gallery-modal'),
      document.getElementById('btn-info-photo-zoom'),
    ].filter((el): el is HTMLElement => el !== null);
    const closeBtn = document.getElementById('btn-close-gallery');
    const grid = document.getElementById('gallery-grid-container')!;
    const inlineGrid = document.getElementById('explorer-photos-grid');
    const countBadge = document.getElementById('explorer-photos-count');
    const dockBtn = document.getElementById('btn-dock-real-photos');

    if (countBadge) countBadge.textContent = String(REAL_PHOTO_GALLERY.length);
    if (dockBtn) dockBtn.textContent = `Ảnh thực tế (${REAL_PHOTO_GALLERY.length})`;

    const openModal = () => {
      if (typeof modal.showModal === 'function') modal.showModal();
      else modal.setAttribute('open', 'true');
    };
    const closeModal = () => {
      if (typeof modal.close === 'function') modal.close();
      else modal.removeAttribute('open');
    };

    grid.innerHTML = REAL_PHOTO_GALLERY.map(
      (item) => `
      <article class="gallery-item">
        <img src="${item.src}" alt="${item.title}" referrerpolicy="no-referrer" loading="lazy" />
        <div class="gallery-item-body">
          <h3 class="gallery-item-title">${item.title}</h3>
          <p class="gallery-item-desc">${item.caption}</p>
        </div>
      </article>
    `
    ).join('');

    if (inlineGrid) {
      inlineGrid.innerHTML = REAL_PHOTO_GALLERY.map(
        (item, idx) => `
        <button type="button" class="explorer-photo-card" data-explorer-photo="${idx}" title="${item.title}">
          <img class="explorer-photo-thumb" src="${item.src}" alt="${item.title}" referrerpolicy="no-referrer" loading="lazy" />
          <span class="explorer-photo-title">${item.title}</span>
        </button>
      `
      ).join('');

      inlineGrid.querySelectorAll<HTMLButtonElement>('[data-explorer-photo]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const idx = Number(btn.getAttribute('data-explorer-photo'));
          this.selectRealPhoto(idx);
        });
      });
    }

    document.getElementById('btn-info-photo-prev')?.addEventListener('click', () => {
      this.selectRealPhoto(this.activeRealPhotoIndex - 1);
    });
    document.getElementById('btn-info-photo-next')?.addEventListener('click', () => {
      this.selectRealPhoto(this.activeRealPhotoIndex + 1);
    });
    document.getElementById('info-image')?.addEventListener('click', () => {
      if (document.getElementById('context-info-card')?.getAttribute('data-card-mode') === 'photo') {
        openModal();
      }
    });

    openBtns.forEach((btn) => btn.addEventListener('click', openModal));
    closeBtn?.addEventListener('click', closeModal);
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });
  }

  public switchMode(nextMode: AppMode): void {
    const prevMode = this.mode;
    this.arenaAutopilot.reset();
    this.mode = nextMode;
    document.body.setAttribute('data-mode', nextMode);
    this.syncAutoRotateState();

    // Stop active autonomous tasks when changing mode
    this.clearPartHoverHighlight();
    if (prevMode === 'assembly' && nextMode !== 'assembly') {
      this.stopAutoAssembly();
    }
    if (prevMode === 'apriltag' && nextMode !== 'apriltag') {
      this.mazeNavigator.stop();
      this.codeExecutor.stop();
      this.mazeScene.root.visible = false;
      this.arenaGroup.visible = true;
      this.jetbot.root.scale.setScalar(1);
      this.contactShadow.scale.setScalar(1);
      this.scene.background = new THREE.Color(0xf2f4f7);
      this.scene.fog = new THREE.FogExp2(0xf2f4f7, 0.03);
      this.controls.minDistance = 0.85;
      this.controls.maxDistance = 18;
      this.codeExecutor.clearTrail();
    } else if (prevMode === 'simulator' && nextMode !== 'simulator') {
      this.codeExecutor.stop();
      this.codeExecutor.clearTrail();
      this.selectedSimObstacle = null;
      this.hoveredSimObstacle = null;
      this.activeSimDrag = null;
      this.controls.enabled = true;
      this.renderer.domElement.style.cursor = '';
      this.syncSimObstacleHighlight();
      this.syncObstacleCustomizerUI();
      this.setAddObstacleMenuOpen(false);
      document.getElementById('sim-obstacle-customizer')?.classList.add('hidden');
      const custBtn = document.getElementById('btn-toggle-obs-customizer');
      custBtn?.setAttribute('aria-pressed', 'false');
      custBtn?.classList.remove('primary');
    } else if (prevMode === 'hand' && nextMode !== 'hand') {
      this.stopHandCamera();
      this.handService.status.simulatedMode = false;
      this.handDebouncer.reset();
      this.handEstopLatched = false;
      this.codeExecutor.stop();
      this.codeExecutor.clearTrail();
      this.handLastLandmarks = null;
      this.syncHandGestureUI();
    }

    // Update top nav active state
    document.querySelectorAll<HTMLButtonElement>('[data-mode-btn]').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-mode-btn') === nextMode);
    });

    // Update bottom dock section visibility & auto-expand when entering interactive modes
    document.getElementById('dock-mode-showroom')?.classList.toggle('hidden', nextMode !== 'showroom');
    document.getElementById('dock-mode-assembly')?.classList.toggle('hidden', nextMode !== 'assembly');
    document.getElementById('dock-mode-simulator')?.classList.toggle('hidden', nextMode !== 'simulator');
    document.getElementById('dock-mode-apriltag')?.classList.toggle('hidden', nextMode !== 'apriltag');
    document.getElementById('dock-mode-hand')?.classList.toggle('hidden', nextMode !== 'hand');

    this.setDockCollapsed(false);

    // Toggle auxiliary overlays (numbered pins always stay hidden — replaced by hover highlight glow)
    document.getElementById('hotspots-layer')?.classList.add('hidden');
    document.getElementById('component-explorer-panel')?.classList.toggle('hidden', nextMode !== 'showroom');
    document.getElementById('sensor-pip-cluster')?.classList.toggle('hidden', nextMode !== 'simulator');
    document.getElementById('gamepad-widget')?.classList.toggle('hidden', nextMode !== 'simulator');
    document.getElementById('apriltag-hud-cluster')?.classList.toggle('hidden', nextMode !== 'apriltag');
    document.getElementById('hand-camera-panel')?.classList.toggle('hidden', nextMode !== 'hand');
    document.getElementById('hand-gesture-panel')?.classList.toggle('hidden', nextMode !== 'hand');
    document
      .getElementById('quad-cam-overlay')
      ?.classList.toggle('hidden', nextMode !== 'simulator' || this.simCameraPreset !== 'quad');
    document
      .getElementById('code-drawer-panel')
      ?.classList.toggle(
        'hidden',
        nextMode !== 'simulator' && nextMode !== 'apriltag'
      );

    this.applySceneLightingForMode(nextMode);

    this.codeExecutor.trail.root.visible =
      nextMode === 'simulator' || nextMode === 'apriltag' || nextMode === 'hand';

    const infoCard = document.getElementById('context-info-card')!;
    if (nextMode === 'showroom') {
      infoCard.classList.add('hidden');
      this.targetExplodedFactor = 0;
      this.setAssemblyStep(7, false);
      this.pose.x = 0;
      this.pose.z = 0;
      this.pose.heading = 0;
      this.updateRobotTransform();
      this.setArenaObstaclesVisible(false);
      this.flyCameraTo([-2.35, 1.85, 2.55], [0, 0.78, 0]);
    } else if (nextMode === 'assembly') {
      infoCard.classList.add('hidden');
      const stepInfoBtn = document.getElementById('btn-assembly-step-info');
      if (stepInfoBtn) {
        stepInfoBtn.setAttribute('aria-pressed', 'false');
        stepInfoBtn.classList.remove('primary');
      }
      this.pose.x = 0;
      this.pose.z = 0;
      this.pose.heading = 0;
      this.updateRobotTransform();
      this.setArenaObstaclesVisible(false);
      this.setAssemblyStep(this.activeAssemblyStep, true);
    } else if (nextMode === 'simulator') {
      infoCard.classList.add('hidden');
      this.targetExplodedFactor = 0;
      this.setAssemblyStep(7, false);
      this.jetbot.groups.rplidarAssy.visible = true;
      this.pose.x = 0;
      this.pose.z = 0;
      this.pose.heading = 0;
      this.updateRobotTransform();
      this.setArenaObstaclesVisible(true);
      this.setSimCameraPreset(this.simCameraPreset, true);
    } else if (nextMode === 'apriltag') {
      infoCard.classList.add('hidden');
      this.targetExplodedFactor = 0;
      this.setAssemblyStep(7, false);
      this.jetbot.groups.rplidarAssy.visible = true;
      this.setArenaObstaclesVisible(false);
      this.arenaGroup.visible = false;
      this.mazeScene.root.visible = true;
      this.jetbot.root.scale.setScalar(0.1);
      this.contactShadow.scale.setScalar(0.1);
      this.applySceneLightingForMode('apriltag');
      this.controls.minDistance = 0.45;
      this.controls.maxDistance = 10;
      this.resetPoseToMazeStart();
      this.flyCameraTo([0, 5.15, -4.65], [0, 0.12, 0.04]);
      this.updateAprilTagHudDom();
    } else if (nextMode === 'hand') {
      infoCard.classList.add('hidden');
      this.targetExplodedFactor = 0;
      this.setAssemblyStep(7, false);
      this.jetbot.groups.rplidarAssy.visible = true;
      this.pose.x = 0;
      this.pose.z = 0;
      this.pose.heading = 0;
      this.pose.linearVelocity = 0;
      this.pose.angularVelocity = 0;
      this.pose.leftRpm = 0;
      this.pose.rightRpm = 0;
      this.updateRobotTransform();
      this.setArenaObstaclesVisible(true);
      this.handEstopLatched = false;
      this.handDebouncer.reset();
      this.setControlPriority('hand');
      this.flyCameraTo([-7.2, 5.4, -7.8], [0, 0.7, 0]);
      void this.populateHandCameraList();
      this.syncHandGestureUI();
    }
  }

  private selectHotspot(id: number): void {
    const hs = JETBOT_HOTSPOTS.find((h) => h.id === id);
    if (!hs) return;

    // Highlight active pin & dock button
    this.hotspotPinEls.forEach((el, key) => {
      el.classList.toggle('active', key === id);
    });
    document.querySelectorAll<HTMLButtonElement>('[data-hotspot-dock]').forEach((btn) => {
      btn.classList.toggle('active', Number(btn.getAttribute('data-hotspot-dock')) === id);
    });

    this.populateInfoCardForHotspot(hs);
    document.getElementById('context-info-card')?.classList.remove('hidden');
    this.flyCameraTo(hs.cameraPos, hs.cameraTarget);
  }

  private populateInfoCardForHotspot(hs: HotspotSpec): void {
    document.getElementById('context-info-card')?.removeAttribute('data-card-mode');
    document.getElementById('info-photo-actions')?.classList.add('hidden');
    document.querySelectorAll<HTMLButtonElement>('[data-explorer-photo]').forEach((btn) => {
      btn.classList.remove('active');
    });
    document.getElementById('info-code')!.textContent = hs.code;
    document.getElementById('info-title')!.textContent = `${hs.id}. ${hs.name}`;
    document.getElementById('info-subtitle')!.textContent = `Vị trí: ${hs.locationLabel}`;
    const lbl1 = document.getElementById('info-meta-label-1');
    const lbl2 = document.getElementById('info-meta-label-2');
    if (lbl1) lbl1.textContent = 'Điện áp hoạt động';
    if (lbl2) lbl2.textContent = 'Giao thức kết nối';
    document.getElementById('info-voltage')!.textContent = hs.voltage;
    document.getElementById('info-protocol')!.textContent = hs.protocol;
    document.getElementById('info-desc')!.textContent = hs.summary;

    const img = document.getElementById('info-image') as HTMLImageElement;
    img.src = hs.image;
    img.alt = hs.name;

    const grid = document.getElementById('info-specs-grid')!;
    grid.innerHTML = hs.specs
      .map(
        (s) => `
      <div class="spec-row">
        <span class="spec-row-label">${s.label}</span>
        <span class="spec-row-val">${s.value}</span>
      </div>
    `
      )
      .join('');
  }

  private setAssemblyStep(stepNum: number, animateCamera = true): void {
    this.activeAssemblyStep = stepNum;
    const state = computeAssemblyStepState(stepNum);
    const g = this.jetbot.groups;

    g.chassis.visible = state.chassis;
    g.motors.visible = state.motors;
    g.frontCaster.visible = state.casters;
    g.rearCaster.visible = state.casters;
    g.smaConnectors.visible = state.smaConnectors;
    g.leftWheel.visible = state.wheels;
    g.rightWheel.visible = state.wheels;
    g.battery.visible = state.battery;
    g.wavesharePcb.visible = state.wavesharePcb;
    g.jetsonNano.visible = state.jetsonNano;
    g.cameraAssy.visible = state.cameraAssy;
    g.rplidarAssy.visible = state.rplidarAssy && this.lidarTierVisible;
    g.antennas.visible = state.antennas;

    // Update UI indicator & step buttons
    const indicator = document.getElementById('assembly-step-indicator');
    if (indicator) {
      indicator.textContent = `Quy trình lắp ráp · Bước ${stepNum} / 7${stepNum === 7 ? ' (Hoàn tất)' : ''}`;
    }

    document.querySelectorAll<HTMLButtonElement>('[data-step-btn]').forEach((btn) => {
      const s = Number(btn.getAttribute('data-step-btn'));
      btn.classList.toggle('active', s === stepNum);
      btn.classList.toggle('completed', s < stepNum);
    });

    const stepInfo = ASSEMBLY_STEPS.find((item) => item.step === stepNum);
    if (stepInfo && this.mode === 'assembly') {
      document.getElementById('context-info-card')?.removeAttribute('data-card-mode');
      document.getElementById('info-photo-actions')?.classList.add('hidden');
      document.getElementById('info-code')!.textContent = `BƯỚC LẮP RÁP 0${stepInfo.step} / 07`;
      document.getElementById('info-title')!.textContent = stepInfo.title;
      document.getElementById('info-subtitle')!.textContent = stepInfo.subtitle;
      const lbl1 = document.getElementById('info-meta-label-1');
      const lbl2 = document.getElementById('info-meta-label-2');
      if (lbl1) lbl1.textContent = 'Trạng thái lắp ráp';
      if (lbl2) lbl2.textContent = 'Vật tư & ốc vít sử dụng';
      document.getElementById('info-voltage')!.textContent = `Bước ${stepInfo.step} / 7 · Chuẩn cơ khí M2.5/M3`;
      document.getElementById('info-protocol')!.textContent = stepInfo.fasteners;
      document.getElementById('info-desc')!.textContent = stepInfo.description;

      const img = document.getElementById('info-image') as HTMLImageElement;
      img.src = stepInfo.image;
      img.alt = stepInfo.title;

      const grid = document.getElementById('info-specs-grid')!;
      grid.innerHTML = stepInfo.checkPoints
        .map(
          (cp, idx) => `
        <div class="spec-row">
          <span class="spec-row-label">Kiểm tra #${idx + 1}</span>
          <span class="spec-row-val">${cp}</span>
        </div>
      `
        )
        .join('');

      if (animateCamera) {
        this.flyCameraTo(stepInfo.cameraPos, stepInfo.cameraTarget);
      }
    }
  }

  private toggleAutoAssembly(): void {
    if (this.autoAssemblyTimer !== null) {
      this.stopAutoAssembly();
      return;
    }
    const btn = document.getElementById('btn-assembly-auto-play');
    if (btn) {
      btn.setAttribute('aria-pressed', 'true');
      btn.textContent = '⏸ Dừng tự động';
      btn.classList.add('active-run');
    }
    // Show left step info panel automatically so user can follow each step
    const card = document.getElementById('context-info-card');
    if (card && card.classList.contains('hidden')) {
      card.classList.remove('hidden');
      const infoBtn = document.getElementById('btn-assembly-step-info');
      infoBtn?.setAttribute('aria-pressed', 'true');
      infoBtn?.classList.add('primary');
    }
    if (this.activeAssemblyStep >= 7) {
      this.setAssemblyStep(1, true);
    }
    this.autoAssemblyTimer = window.setInterval(() => {
      if (this.mode !== 'assembly') {
        this.stopAutoAssembly();
        return;
      }
      if (this.activeAssemblyStep >= 7) {
        this.stopAutoAssembly();
        return;
      }
      this.setAssemblyStep(this.activeAssemblyStep + 1, true);
    }, 1800);
  }

  private stopAutoAssembly(): void {
    if (this.autoAssemblyTimer !== null) {
      window.clearInterval(this.autoAssemblyTimer);
      this.autoAssemblyTimer = null;
    }
    const btn = document.getElementById('btn-assembly-auto-play');
    if (btn) {
      btn.setAttribute('aria-pressed', 'false');
      btn.textContent = '▶ Lắp ráp tự động';
      btn.classList.remove('active-run');
    }
  }

  private flyCameraTo(
    pos: [number, number, number],
    target: [number, number, number]
  ): void {
    const prefersReducedMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const duration = prefersReducedMotion ? 0 : 0.72;
    gsap.to(this.camera.position, {
      x: pos[0],
      y: pos[1],
      z: pos[2],
      duration,
      ease: 'power2.out',
    });
    gsap.to(this.controls.target, {
      x: target[0],
      y: target[1],
      z: target[2],
      duration,
      ease: 'power2.out',
    });
  }

  private readCombinedDriveInput(dt: number): DriveInput {
    let throttle = this.virtualDrive.throttle;
    let steering = this.virtualDrive.steering;

    // Keyboard WASD / Arrow Keys
    if (this.heldKeys.has('w') || this.heldKeys.has('arrowup')) throttle = 1;
    if (this.heldKeys.has('s') || this.heldKeys.has('arrowdown')) throttle = -1;
    if (this.heldKeys.has('a') || this.heldKeys.has('arrowleft')) steering = -1;
    if (this.heldKeys.has('d') || this.heldKeys.has('arrowright')) steering = 1;

    // Physical Web Gamepad API
    if (typeof navigator.getGamepads === 'function') {
      const pads = navigator.getGamepads();
      for (const gp of pads) {
        if (!gp || !gp.connected) continue;
        const ly = -(gp.axes[1] ?? 0);
        const rx = gp.axes[2] ?? gp.axes[0] ?? 0;
        if (Math.abs(ly) > 0.12) throttle = ly;
        if (Math.abs(rx) > 0.12) steering = rx;
        break;
      }
    }

    if (this.autopilotEnabled && this.mode === 'simulator' && !this.codeExecutor.running) {
      if (Math.abs(throttle) <= 0.05 && Math.abs(steering) <= 0.05) {
        return this.arenaAutopilot.drive(this.pose, this.obstacles, dt);
      }
      this.arenaAutopilot.reset();
    }

    return {
      throttle,
      steering,
      speedMultiplier: this.virtualDrive.speedMultiplier,
    };
  }

  private updateRobotTransform(): void {
    this.jetbot.root.position.set(this.pose.x, 0, this.pose.z);
    this.jetbot.root.rotation.y = this.pose.heading;

    this.contactShadow.position.set(this.pose.x, 0.004, this.pose.z);

    const anim = this.jetbot.animatable;
    anim.leftWheelSpin.rotation.x = this.pose.leftWheelAngle;
    anim.rightWheelSpin.rotation.x = this.pose.rightWheelAngle;
    anim.frontCasterSwivel.rotation.y = this.pose.casterSwivelAngle;
    anim.rearCasterSwivel.rotation.y = this.pose.casterSwivelAngle;
    anim.frontCasterRoller.rotation.x = this.pose.casterRollAngle;
    anim.rearCasterRoller.rotation.x = this.pose.casterRollAngle;
  }

  private updateExplodedGroups(dt: number): void {
    this.explodedFactor = THREE.MathUtils.damp(
      this.explodedFactor,
      this.targetExplodedFactor,
      8,
      dt
    );
    const offsets = computeExplodedOffsets(this.explodedFactor);
    const g = this.jetbot.groups;

    g.chassis.position.set(...offsets.chassis);
    g.motors.position.set(...offsets.motors);
    g.leftWheel.position.set(...offsets.leftWheel);
    g.rightWheel.position.set(...offsets.rightWheel);
    g.frontCaster.position.set(...offsets.frontCaster);
    g.rearCaster.position.set(...offsets.rearCaster);
    g.battery.position.set(...offsets.battery);
    g.wavesharePcb.position.set(...offsets.wavesharePcb);
    g.antennas.position.set(...offsets.antennas);
    g.jetsonNano.position.set(...offsets.jetsonNano);
    g.cameraAssy.position.set(...offsets.cameraAssy);
    g.rplidarAssy.position.set(...offsets.rplidarAssy);
  }

  private performLidarScanAndDrawRadar(): void {
    this.jetbot.lidarOriginAnchor.getWorldPosition(_lidarOriginWorld);
    const maxRange = 12.0;
    const scanY = LIDAR_VISUAL_CONFIG.scanPlaneY;
    const n = this.lidarRaysCount;

    const fanPosAttr = this.lidarFanMesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    const fanColAttr = this.lidarFanMesh.geometry.getAttribute('color') as THREE.BufferAttribute;
    const linePosAttr = this.lidarLinesMesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    const lineColAttr = this.lidarLinesMesh.geometry.getAttribute('color') as THREE.BufferAttribute;
    const contourPosAttr = this.lidarContourMesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    const contourColAttr = this.lidarContourMesh.geometry.getAttribute('color') as THREE.BufferAttribute;
    const ptPosAttr = this.lidarPointsMesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    const ptColAttr = this.lidarPointsMesh.geometry.getAttribute('color') as THREE.BufferAttribute;

    let minHitDist = maxRange;
    const sweep = this.jetbot.animatable.rplidarTurret.rotation.y;
    const fullTurn = Math.PI * 2;
    const trailRad = LIDAR_VISUAL_CONFIG.sweepTrailingRad;
    const bounds = [...this.scanBounds.values()];

    // Pass 1: Analytical raycast against all obstacles & walls + populate rays & hit dots
    for (let i = 0; i < n; i++) {
      const localAngle = (i / n) * fullTurn;
      const worldAngle = localAngle + this.pose.heading;
      _rayDir.set(Math.sin(worldAngle), 0, Math.cos(worldAngle));
      this.scanRay.set(_lidarOriginWorld, _rayDir);
      // Raycast at y = 0.45 so low walls & barriers are reliably intersected
      this.scanRay.origin.y = 0.45;

      let hitDist = maxRange;
      for (const box of bounds) {
        if (this.scanRay.intersectBox(box, this.scanHit)) {
          hitDist = Math.min(hitDist, this.scanHit.distanceTo(this.scanRay.origin));
        }
      }
      this.lidarDistances[i] = hitDist;
      if (hitDist < minHitDist) minHitDist = hitDist;

      const isHit = hitDist < maxRange - 0.05;
      const surfaceDist = isHit ? Math.max(0.15, hitDist - 0.025) : maxRange;
      const endX = _lidarOriginWorld.x + _rayDir.x * surfaceDist;
      const endZ = _lidarOriginWorld.z + _rayDir.z * surfaceDist;

      this.lidarHitX[i] = endX;
      this.lidarHitZ[i] = endZ;
      this.lidarIsHit[i] = isHit ? 1 : 0;

      // Exact angular age behind the spinning RPLIDAR turret (turret rotation.y decreases over time)
      const trailAge = THREE.MathUtils.euclideanModulo(localAngle - sweep, fullTurn);
      const inTrail = trailAge < trailRad;
      const leadSharp = Math.exp(-trailAge / 0.12); // tight bright leading laser beam
      const trailGlow = inTrail ? Math.pow(1 - trailAge / trailRad, 2.2) : 0;
      const persistence = Math.exp(-trailAge / 2.6); // phosphor decay over full revolution
      this.lidarPulse[i] = Math.max(leadSharp, trailGlow * 0.72);

      // Clean uniform-plane laser rays (bright leading sweep + subtle ambient guide outside)
      linePosAttr.setXYZ(i * 2, _lidarOriginWorld.x, _lidarOriginWorld.y, _lidarOriginWorld.z);
      linePosAttr.setXYZ(i * 2 + 1, endX, scanY, endZ);

      const rayAlpha = Math.min(
        1,
        LIDAR_VISUAL_CONFIG.rayAmbientOpacity +
          trailGlow * 0.26 +
          leadSharp * LIDAR_VISUAL_CONFIG.raySweepOpacity
      );
      const rCol = 1.0;
      const gCol = 0.14 + leadSharp * 0.42;
      const bCol = 0.16 + leadSharp * 0.28;
      lineColAttr.setXYZW(i * 2, rCol, gCol, bCol, rayAlpha * 0.52);
      lineColAttr.setXYZW(i * 2 + 1, rCol, gCol, bCol, rayAlpha);

      // Hit point cloud resting cleanly on every obstacle & wall face with flash-and-decay animation
      const br = LIDAR_VISUAL_CONFIG.hitDotBrightness;
      const dotIntensity = (0.42 + persistence * 0.42 + leadSharp * 0.55) * br;
      ptPosAttr.setXYZ(i, endX, isHit ? scanY : -100, endZ);
      ptColAttr.setXYZ(
        i,
        Math.min(1.5, dotIntensity),
        Math.min(1.2, (0.09 + leadSharp * 0.52) * br),
        Math.min(1.1, (0.1 + leadSharp * 0.36) * br)
      );
    }

    // Pass 2: Volumetric translucent sweeping laser fan + glowing scanned surface contours
    for (let i = 0; i < n; i++) {
      const next = (i + 1) % n;
      const x1 = this.lidarHitX[i];
      const z1 = this.lidarHitZ[i];
      const x2 = this.lidarHitX[next];
      const z2 = this.lidarHitZ[next];
      const p1 = this.lidarPulse[i];
      const p2 = this.lidarPulse[next];

      const vBase = i * 3;
      fanPosAttr.setXYZ(vBase, _lidarOriginWorld.x, _lidarOriginWorld.y, _lidarOriginWorld.z);
      fanPosAttr.setXYZ(vBase + 1, x1, scanY, z1);
      fanPosAttr.setXYZ(vBase + 2, x2, scanY, z2);

      const aCenter = Math.min(0.45, 0.015 + Math.max(p1, p2) * LIDAR_VISUAL_CONFIG.sweepFanOpacity * 1.05);
      const aEdge1 = Math.min(0.42, 0.01 + p1 * LIDAR_VISUAL_CONFIG.sweepFanOpacity * 0.72);
      const aEdge2 = Math.min(0.42, 0.01 + p2 * LIDAR_VISUAL_CONFIG.sweepFanOpacity * 0.72);

      fanColAttr.setXYZW(vBase, 1.0, 0.16, 0.18, aCenter);
      fanColAttr.setXYZW(vBase + 1, 1.0, 0.12 + p1 * 0.18, 0.14 + p1 * 0.1, aEdge1);
      fanColAttr.setXYZW(vBase + 2, 1.0, 0.12 + p2 * 0.18, 0.14 + p2 * 0.1, aEdge2);

      // Connect adjacent hit points on the same surface to paint a crisp glowing laser trace
      const segDist = Math.hypot(x2 - x1, z2 - z1);
      if (this.lidarIsHit[i] && this.lidarIsHit[next] && segDist < 0.72) {
        contourPosAttr.setXYZ(i * 2, x1, scanY, z1);
        contourPosAttr.setXYZ(i * 2 + 1, x2, scanY, z2);
        const cAlpha1 = Math.min(1, (0.16 + p1 * 0.84) * LIDAR_VISUAL_CONFIG.contourOpacity);
        const cAlpha2 = Math.min(1, (0.16 + p2 * 0.84) * LIDAR_VISUAL_CONFIG.contourOpacity);
        contourColAttr.setXYZW(i * 2, 1.0, 0.16 + p1 * 0.34, 0.18 + p1 * 0.2, cAlpha1);
        contourColAttr.setXYZW(i * 2 + 1, 1.0, 0.16 + p2 * 0.34, 0.18 + p2 * 0.2, cAlpha2);
      } else {
        contourPosAttr.setXYZ(i * 2, 0, -100, 0);
        contourPosAttr.setXYZ(i * 2 + 1, 0, -100, 0);
        contourColAttr.setXYZW(i * 2, 0, 0, 0, 0);
        contourColAttr.setXYZW(i * 2 + 1, 0, 0, 0, 0);
      }
    }

    fanPosAttr.needsUpdate = true;
    fanColAttr.needsUpdate = true;
    linePosAttr.needsUpdate = true;
    lineColAttr.needsUpdate = true;
    contourPosAttr.needsUpdate = true;
    contourColAttr.needsUpdate = true;
    ptPosAttr.needsUpdate = true;
    ptColAttr.needsUpdate = true;

    if (this.elapsedTotal - this.lastRadarUpdate < 1 / 30) return;
    this.lastRadarUpdate = this.elapsedTotal;

    // Draw HiDPI 2D ROS-Style SLAM Occupancy & Laser Scan Radar Map
    const radarCanvas = document.getElementById(
      'lidar-radar-canvas'
    ) as HTMLCanvasElement | null;
    if (!radarCanvas) return;
    const ctx = radarCanvas.getContext('2d');
    if (!ctx) return;

    const w = radarCanvas.width;
    const h = radarCanvas.height;
    const cx = w / 2;
    const cy = h / 2 + 2;
    const maxPixR = Math.min(cx, cy) - 18;

    // Deep slate radar backdrop
    ctx.fillStyle = '#070b12';
    ctx.fillRect(0, 0, w, h);

    // Subtle radial scope vignette
    const bgGrad = ctx.createRadialGradient(cx, cy, 4, cx, cy, maxPixR);
    bgGrad.addColorStop(0, 'rgba(15, 25, 38, 0.92)');
    bgGrad.addColorStop(1, 'rgba(7, 11, 18, 0.96)');
    ctx.fillStyle = bgGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, maxPixR, 0, fullTurn);
    ctx.fill();

    // Concentric distance rings (0.4m, 0.8m, 1.2m)
    ctx.lineWidth = 1.2;
    for (const [rFrac, label] of [
      [1 / 3, '0.4m'],
      [2 / 3, '0.8m'],
      [1.0, '1.2m'],
    ] as const) {
      const rPx = maxPixR * rFrac;
      ctx.strokeStyle = rFrac === 1.0 ? 'rgba(148, 163, 184, 0.28)' : 'rgba(148, 163, 184, 0.14)';
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, fullTurn);
      ctx.stroke();

      ctx.fillStyle = 'rgba(148, 163, 184, 0.58)';
      ctx.font = '600 13px JetBrains Mono, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText(label, cx + 4, cy - rPx + 14);
    }

    // Polar crosshairs & outer 30-degree ticks
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - maxPixR, cy);
    ctx.lineTo(cx + maxPixR, cy);
    ctx.moveTo(cx, cy - maxPixR);
    ctx.lineTo(cx, cy + maxPixR);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    for (let deg = 0; deg < 360; deg += 30) {
      const rad = (deg * Math.PI) / 180;
      const inner = deg % 90 === 0 ? maxPixR - 8 : maxPixR - 5;
      ctx.beginPath();
      ctx.moveTo(cx + Math.sin(rad) * inner, cy - Math.cos(rad) * inner);
      ctx.lineTo(cx + Math.sin(rad) * maxPixR, cy - Math.cos(rad) * maxPixR);
      ctx.stroke();
    }

    // Camera forward 100-deg FOV indicator wedge (aligns visually with left FPV card)
    ctx.save();
    ctx.strokeStyle = 'rgba(163, 230, 53, 0.22)';
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.2;
    const fovHalf = (50 * Math.PI) / 180;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx - Math.sin(fovHalf) * maxPixR, cy - Math.cos(fovHalf) * maxPixR);
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.sin(fovHalf) * maxPixR, cy - Math.cos(fovHalf) * maxPixR);
    ctx.stroke();
    ctx.restore();

    // Free-space visibility polygon (SLAM scanned open floor vs obstacle shadow)
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const localAngle = (i / n) * fullTurn;
      const normR = Math.min(1, this.lidarDistances[i] / maxRange) * maxPixR;
      const px = cx - Math.sin(localAngle) * normR;
      const py = cy - Math.cos(localAngle) * normR;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(56, 189, 248, 0.08)';
    ctx.fill();

    // Rotating translucent sweep trail wedge synced to 3D turret
    const sweepCanvasAngle = -sweep - Math.PI / 2;
    const trailSteps = 12;
    const radarTrailSpan = 1.15;
    for (let s = 0; s < trailSteps; s++) {
      const frac0 = s / trailSteps;
      const frac1 = (s + 1) / trailSteps;
      const a0 = sweepCanvasAngle - frac0 * radarTrailSpan;
      const a1 = sweepCanvasAngle - frac1 * radarTrailSpan;
      const alpha = Math.pow(1 - frac0, 2.0) * 0.22;
      ctx.fillStyle = `rgba(244, 63, 94, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxPixR, a1, a0, false);
      ctx.closePath();
      ctx.fill();
    }

    // Leading active sweep laser line
    ctx.strokeStyle = 'rgba(255, 110, 120, 0.85)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx - Math.sin(sweep) * maxPixR, cy - Math.cos(sweep) * maxPixR);
    ctx.stroke();

    // Connected obstacle contour edges + crisp proximity-coded scan points
    ctx.lineCap = 'round';
    for (let i = 0; i < n; i++) {
      const next = (i + 1) % n;
      if (!this.lidarIsHit[i]) continue;

      const a1 = (i / n) * fullTurn;
      const d1 = this.lidarDistances[i];
      const r1 = Math.min(1, d1 / maxRange) * maxPixR;
      const px1 = cx - Math.sin(a1) * r1;
      const py1 = cy - Math.cos(a1) * r1;

      const closeDanger = d1 < 2.6;
      const midCaution = d1 < 4.8;
      const colorHex = closeDanger ? '#ff3b4e' : midCaution ? '#fb923c' : '#38bdf8';

      if (this.lidarIsHit[next]) {
        const worldGap = Math.hypot(
          this.lidarHitX[next] - this.lidarHitX[i],
          this.lidarHitZ[next] - this.lidarHitZ[i]
        );
        if (worldGap < 0.72) {
          const a2 = (next / n) * fullTurn;
          const r2 = Math.min(1, this.lidarDistances[next] / maxRange) * maxPixR;
          const px2 = cx - Math.sin(a2) * r2;
          const py2 = cy - Math.cos(a2) * r2;
          ctx.strokeStyle = colorHex;
          ctx.lineWidth = 3.0;
          ctx.beginPath();
          ctx.moveTo(px1, py1);
          ctx.lineTo(px2, py2);
          ctx.stroke();
        }
      }

      // Crisp circular scan point (flares slightly when freshly swept)
      const pulse = this.lidarPulse[i];
      ctx.fillStyle = pulse > 0.45 ? '#fff1f2' : colorHex;
      ctx.beginPath();
      ctx.arc(px1, py1, pulse > 0.45 ? 3.2 : 2.1, 0, fullTurn);
      ctx.fill();
    }

    // Robot directional forward chevron at center
    ctx.fillStyle = '#a3e635';
    ctx.beginPath();
    ctx.moveTo(cx, cy - 11);
    ctx.lineTo(cx + 7.5, cy + 7);
    ctx.lineTo(cx, cy + 3);
    ctx.lineTo(cx - 7.5, cy + 7);
    ctx.closePath();
    ctx.fill();

    // Compact corner telemetry tags (well outside radar circle)
    const hdgDeg = Math.round(
      THREE.MathUtils.euclideanModulo((-this.pose.heading * 180) / Math.PI, 360)
    );
    ctx.font = '600 13.5px JetBrains Mono, monospace';
    ctx.fillStyle = 'rgba(203, 213, 225, 0.78)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(`HDG ${String(hdgDeg).padStart(3, '0')}°`, 12, 10);

    ctx.textAlign = 'right';
    ctx.fillStyle = minHitDist < 2.6 ? '#fb7185' : 'rgba(163, 230, 53, 0.85)';
    ctx.fillText(minHitDist < 2.6 ? 'CẬN VẬT CẢN' : 'AN TOÀN', w - 12, 10);

    const hudEl = document.getElementById('lidar-hud-text');
    if (hudEl) {
      hudEl.textContent = `Quét: ${this.lidarRaysCount} tia · Gần nhất: ${(minHitDist * 0.1).toFixed(2)}m`;
    }
  }

  private renderFpvCameraPiP(): void {
    const fpvCanvas = document.getElementById(
      'fpv-canvas'
    ) as HTMLCanvasElement | null;
    if (!fpvCanvas) return;

    if (!this.fpvRenderer) {
      this.fpvRenderer = new THREE.WebGLRenderer({
        canvas: fpvCanvas,
        antialias: !isSoftwareGl,
      });
      this.fpvRenderer.outputColorSpace = THREE.SRGBColorSpace;
      this.fpvRenderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.fpvRenderer.toneMappingExposure = 1.18;
      this.fpvRenderer.setSize(480, 300, false);
    }

    this.jetbot.fpvCameraAnchor.getWorldPosition(_fpvWorldPos);
    this.jetbot.fpvCameraAnchor.getWorldQuaternion(_fpvWorldQuat);

    this.fpvCamera.position.copy(_fpvWorldPos);
    _fpvLookDir.set(0, -0.02, 1).applyQuaternion(_fpvWorldQuat).add(_fpvWorldPos);
    this.fpvCamera.lookAt(_fpvLookDir);

    // Hide all virtual LiDAR overlays & obstacle highlight frames during physical FPV camera capture
    const prevLidar = this.lidarLinesMesh.visible;
    const prevHighlight = this.simObstacleHighlight.visible;
    this.setLidarVisualsVisible(false);
    this.simObstacleHighlight.visible = false;
    this.fpvRenderer.render(this.scene, this.fpvCamera);
    this.setLidarVisualsVisible(prevLidar);
    this.simObstacleHighlight.visible = prevHighlight;
  }

  private renderAprilTagFpvAndOverlay(): void {
    const fpvCanvas = document.getElementById(
      'apriltag-fpv-canvas'
    ) as HTMLCanvasElement | null;
    if (!fpvCanvas) return;

    if (!this.apriltagFpvRenderer) {
      this.apriltagFpvRenderer = new THREE.WebGLRenderer({
        canvas: fpvCanvas,
        antialias: false,
      });
      this.apriltagFpvRenderer.outputColorSpace = THREE.SRGBColorSpace;
      this.apriltagFpvRenderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.apriltagFpvRenderer.setSize(224, 168, false);
    }

    this.jetbot.root.updateMatrixWorld(true);
    this.jetbot.fpvCameraAnchor.getWorldPosition(_fpvWorldPos);
    const lookX = _fpvWorldPos.x + Math.sin(this.pose.heading);
    const lookZ = _fpvWorldPos.z + Math.cos(this.pose.heading);
    this.apriltagFpvCamera.position.copy(_fpvWorldPos);
    this.apriltagFpvCamera.lookAt(lookX, _fpvWorldPos.y, lookZ);
    this.apriltagFpvRenderer.render(this.scene, this.apriltagFpvCamera);

    // Draw AprilTag green detection box + red center dot + ID / z_m overlay
    const overlay = document.getElementById(
      'apriltag-fpv-overlay'
    ) as HTMLCanvasElement | null;
    if (!overlay) return;
    const ctx = overlay.getContext('2d');
    if (!ctx) return;

    const w = overlay.width;
    const h = overlay.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle center crosshair
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2 - 8, h / 2);
    ctx.lineTo(w / 2 + 8, h / 2);
    ctx.moveTo(w / 2, h / 2 - 8);
    ctx.lineTo(w / 2, h / 2 + 8);
    ctx.stroke();

    const scaleX = w / CAMERA_INTRINSICS.width;
    const scaleY = h / CAMERA_INTRINSICS.height;

    for (const tag of this.mazeNavigator.lastCameraResult.visibleTags) {
      if (tag.corners.length === 4) {
        ctx.strokeStyle = '#4ade80';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(tag.corners[0][0] * scaleX, tag.corners[0][1] * scaleY);
        for (let i = 1; i < 4; i++) {
          ctx.lineTo(tag.corners[i][0] * scaleX, tag.corners[i][1] * scaleY);
        }
        ctx.closePath();
        ctx.stroke();
      }
      const cx = tag.centerX * scaleX;
      const cy = tag.centerY * scaleY;
      ctx.fillStyle = '#ef4444';
      ctx.beginPath();
      ctx.arc(cx, cy, 3, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = 'rgba(9, 12, 16, 0.72)';
      ctx.fillRect(Math.max(2, cx - 34), Math.max(2, cy - 22), 78, 14);
      ctx.fillStyle = '#a3e635';
      ctx.font = 'bold 9.5px JetBrains Mono, monospace';
      ctx.fillText(
        `ID:${tag.tagId} z=${tag.zM.toFixed(2)}m`,
        Math.max(4, cx - 31),
        Math.max(12, cy - 12)
      );
    }
  }

  private updateAprilTagHudDom(): void {
    const st = this.mazeNavigator.getStatus();
    const cam = this.mazeNavigator.lastCameraResult;
    const lid = this.mazeNavigator.lastLidarResult;
    const ts = this.mazeNavigator.tagState;

    const targetEl = document.getElementById('at-target-label');
    if (targetEl) targetEl.textContent = `TAG ${st.targetTagId}`;

    const runEl = document.getElementById('at-run-label');
    if (runEl) runEl.textContent = `${st.currentRun}/${st.totalRuns}`;

    const phaseEl = document.getElementById('at-phase-label');
    if (phaseEl) {
      phaseEl.textContent = st.phase;
      phaseEl.classList.toggle('warn', st.phase === 'OBSTACLE_STOP');
    }

    const roadEl = document.getElementById('at-road-label');
    if (roadEl) {
      roadEl.textContent = cam.roadStatus;
      roadEl.classList.toggle('ok', cam.roadStatus === 'Đường trống');
      roadEl.classList.toggle('warn', cam.roadStatus === 'Vật cản');
    }

    const lidarEl = document.getElementById('at-lidar-label');
    if (lidarEl) {
      lidarEl.textContent = lid.obstacleStop
        ? `${lid.frontMinM.toFixed(2)} m (DỪNG)`
        : `${lid.frontMinM.toFixed(2)} m`;
      lidarEl.classList.toggle('warn', lid.obstacleStop);
    }

    const poseEl = document.getElementById('at-tag-pose-label');
    if (poseEl) {
      poseEl.textContent =
        ts.seen && ts.tag_id !== null
          ? `ID ${ts.tag_id} · x=${ts.x_m.toFixed(2)}m · z=${ts.z_m.toFixed(2)}m`
          : 'Chưa thấy tag';
    }

    const footEl = document.getElementById('at-status-line');
    if (footEl) footEl.textContent = st.statusMessage;

    const summaryEl = document.getElementById('maze-dock-summary');
    if (summaryEl) {
      const doneRuns = st.runHistory.filter((r) => r.success).length;
      const themeNames: Record<MazeTheme, string> = {
        lab: 'Phòng TN',
        classroom: 'Lớp học',
        bedroom: 'Phòng ngủ',
      };
      const themeName = themeNames[this.mazeScene.getTheme()] ?? 'Phòng TN';
      summaryEl.textContent = `${themeName} · Đạt: ${doneRuns}/${st.totalRuns} · Tag: ${st.completedTagsInRun}/4 · Va chạm: ${st.collisionsInRun} · Vạch đỏ: ${st.redLineCrossingsInRun}`;
    }

    // Live AprilTag / LIDAR verification check indicators
    const tagCheckEl = document.getElementById('at-check-tag');
    if (tagCheckEl) {
      if (ts.seen && ts.tag_id !== null) {
        const err = Math.abs(ts.z_m - 0.8);
        const within = err <= 0.1;
        tagCheckEl.textContent = `ID ${ts.tag_id} · z=${ts.z_m.toFixed(2)}m${within ? ' (ĐẠT ≤0.10)' : ''}`;
        tagCheckEl.classList.toggle('ok', within);
        tagCheckEl.classList.toggle('warn', !within && ts.z_m < 0.25);
      } else {
        tagCheckEl.textContent = '0.80 m ± 0.10 m';
        tagCheckEl.classList.remove('ok', 'warn');
      }
    }

    const obsCheckEl = document.getElementById('at-check-lidar');
    if (obsCheckEl) {
      if (lid.obstacleStop) {
        obsCheckEl.textContent = `${lid.frontMinM.toFixed(2)}m ≤ 0.50m (DỪNG)`;
        obsCheckEl.classList.add('warn');
        obsCheckEl.classList.remove('ok');
      } else {
        obsCheckEl.textContent = `An toàn (${lid.frontMinM.toFixed(2)}m)`;
        obsCheckEl.classList.add('ok');
        obsCheckEl.classList.remove('warn');
      }
    }

    // Live 3-run verification history log
    const historyEl = document.getElementById('at-run-history-list');
    if (historyEl) {
      const rows: string[] = [];
      for (let i = 1; i <= 3; i++) {
        const rec = st.runHistory.find((r) => r.runIndex === i);
        if (rec) {
          rows.push(
            `<div class="at-run-item ${rec.success ? 'pass' : 'fail'}"><span>Lượt ${i}</span><span>${rec.completedTags}/4 tag · ${rec.collisions} vc · ${rec.redLineCrossings} vđ</span><strong>${rec.success ? 'ĐẠT' : 'CHƯA'}</strong></div>`
          );
        } else if (st.running && st.currentRun === i) {
          rows.push(
            `<div class="at-run-item active"><span>Lượt ${i}</span><span>${st.completedTagsInRun}/4 tag · ${st.collisionsInRun} vc · ${st.redLineCrossingsInRun} vđ</span><strong>ĐANG CHẠY</strong></div>`
          );
        } else {
          rows.push(
            `<div class="at-run-item pending"><span>Lượt ${i}</span><span>Chưa chạy</span><strong>—</strong></div>`
          );
        }
      }
      historyEl.innerHTML = rows.join('');
    }
  }

  private syncCodeStatusDom(): void {
    const codeStatus = document.getElementById('bot-code-status');
    if (!codeStatus) return;
    const cs = this.codeExecutor.getStatus();
    if (cs.running) {
      codeStatus.classList.remove('error');
      codeStatus.textContent = `Đang chạy bước ${cs.currentStepIndex + 1}/${cs.totalSteps} · ${cs.penDown ? 'Hạ bút' : 'Nhấc bút'}`;
    } else if (cs.finished || cs.stoppedReason.startsWith('Dừng')) {
      codeStatus.classList.toggle('error', cs.stoppedReason.includes('an toàn'));
      codeStatus.textContent = cs.stoppedReason;
    }
  }

  private initHandGestureUI(): void {
    this.handService.onStreamEnded = () => {
      this.handLastLandmarks = null;
      this.handDebouncer.reset();
      this.emitHandCommand('STOP', 'STOP', 0, 0, 'webcam');
      this.syncHandGestureUI();
    };
    const toggleCam = () => {
      if (this.handService.status.cameraActive) {
        this.stopHandCamera();
      } else {
        void this.startHandCamera();
      }
    };
    const toggleSim = () => {
      const next = !this.handService.status.simulatedMode;
      if (next) {
        this.stopHandCamera();
        this.handService.status.cameraError = null;
        this.handService.status.simulatedMode = true;
        this.handEstopLatched = false;
        this.handDebouncer.force(this.handSimulatedGesture);
        this.emitHandCommand(
          this.handSimulatedGesture,
          this.handSimulatedGesture,
          0.95,
          0,
          'simulated'
        );
      } else {
        this.handService.status.simulatedMode = false;
        this.handLastLandmarks = null;
        this.handSimFps = 0;
        this.handSimLastFrameTs = 0;
        this.handDebouncer.reset();
        this.emitHandCommand('STOP', 'STOP', 0, 0, 'simulated');
      }
      this.syncHandGestureUI();
    };

    document.getElementById('btn-hand-camera-toggle')?.addEventListener('click', toggleCam);
    document.getElementById('btn-dock-hand-cam')?.addEventListener('click', toggleCam);
    document.getElementById('btn-hand-sim-toggle')?.addEventListener('click', toggleSim);
    document.getElementById('btn-dock-hand-sim')?.addEventListener('click', toggleSim);

    document.getElementById('hand-camera-select')?.addEventListener('change', (e) => {
      const select = e.currentTarget as HTMLSelectElement;
      if (this.handService.status.cameraActive) {
        void this.startHandCamera(select.value || undefined);
      }
    });

    const skelBtn = document.getElementById('btn-hand-skeleton-toggle');
    skelBtn?.addEventListener('click', () => {
      this.handSkeletonVisible = !this.handSkeletonVisible;
      skelBtn.setAttribute('aria-pressed', String(this.handSkeletonVisible));
      skelBtn.classList.toggle('primary', this.handSkeletonVisible);
      skelBtn.textContent = `Khung xương: ${this.handSkeletonVisible ? 'BẬT' : 'TẮT'}`;
    });

    document.querySelectorAll<HTMLButtonElement>('[data-sim-gesture]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const g = btn.getAttribute('data-sim-gesture') as HandGestureCommand | null;
        if (!g) return;
        this.triggerSimulatedGesture(g);
      });
    });

    document.querySelectorAll<HTMLButtonElement>('[data-priority-src]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const src = btn.getAttribute('data-priority-src') as ControlSourcePriority | null;
        if (src) this.setControlPriority(src);
      });
    });

    document.getElementById('btn-hand-estop')?.addEventListener('click', () => {
      this.triggerEmergencyStop();
    });
    document.getElementById('btn-dock-hand-estop')?.addEventListener('click', () => {
      this.triggerEmergencyStop();
    });

    document.getElementById('btn-dock-hand-reset')?.addEventListener('click', () => {
      this.pose.x = 0;
      this.pose.z = 0;
      this.pose.heading = 0;
      this.pose.linearVelocity = 0;
      this.pose.angularVelocity = 0;
      this.pose.leftRpm = 0;
      this.pose.rightRpm = 0;
      this.updateRobotTransform();
      this.codeExecutor.clearTrail();
      this.handEstopLatched = false;
      this.syncHandGestureUI();
    });

    this.syncHandGestureUI();
  }

  private async populateHandCameraList(): Promise<void> {
    const select = document.getElementById('hand-camera-select') as HTMLSelectElement | null;
    if (!select) return;
    const prevValue = select.value;
    const devices = await this.handService.listCameras();
    select.textContent = '';
    const defaultOpt = document.createElement('option');
    defaultOpt.value = '';
    defaultOpt.textContent = 'Camera mặc định';
    select.appendChild(defaultOpt);
    devices.forEach((dev, idx) => {
      const opt = document.createElement('option');
      opt.value = dev.deviceId;
      opt.textContent = dev.label || `Camera ${idx + 1}`;
      select.appendChild(opt);
    });
    if (prevValue && devices.some((d) => d.deviceId === prevValue)) {
      select.value = prevValue;
    }
  }

  private async startHandCamera(deviceId?: string): Promise<void> {
    if (this.handCameraStarting) return;
    const video = document.getElementById('hand-video') as HTMLVideoElement | null;
    if (!video) return;
    const select = document.getElementById('hand-camera-select') as HTMLSelectElement | null;
    const targetDevice = deviceId ?? (select?.value || undefined);

    this.handCameraStarting = true;
    this.handService.status.simulatedMode = false;
    this.handEstopLatched = false;
    this.handSafetyBlockedReason = null;
    this.handDebouncer.reset();
    try {
      const res = await this.handService.startCamera(video, targetDevice);
      if (res.ok) {
        this.handLastSeenMs = performance.now();
        await this.populateHandCameraList();
      } else {
        this.emitHandCommand('STOP', 'STOP', 0, 0, 'webcam');
      }
    } finally {
      this.handCameraStarting = false;
      this.syncHandGestureUI();
    }
  }

  private stopHandCamera(): void {
    const video = document.getElementById('hand-video') as HTMLVideoElement | null;
    this.handService.stopCamera(video);
    this.handLastLandmarks = null;
    if (!this.handService.status.simulatedMode) {
      this.emitHandCommand('STOP', 'STOP', 0, 0, 'webcam');
    }
    this.syncHandGestureUI();
  }

  private setControlPriority(src: ControlSourcePriority): void {
    this.controlPriority = src;
    if (src !== 'code' && this.codeExecutor.running) {
      this.codeExecutor.stop(`Chuyển ưu tiên sang ${src}`);
    }
    if (src !== 'manual') {
      this.heldKeys.clear();
      this.virtualDrive.throttle = 0;
      this.virtualDrive.steering = 0;
    }
    if (src === 'hand' || src === 'manual' || src === 'code') {
      this.handEstopLatched = false;
    }
    this.syncHandGestureUI();
  }

  private triggerSimulatedGesture(gesture: HandGestureCommand): void {
    this.handSimulatedGesture = gesture;
    this.handEstopLatched = false;
    if (!this.handService.status.simulatedMode) {
      this.stopHandCamera();
      this.handService.status.cameraError = null;
      this.handService.status.simulatedMode = true;
    }
    this.handDebouncer.force(gesture);
    const lm = buildSimulatedHandLandmarks(gesture, performance.now() / 1000);
    const cls = classifyHandGesture(lm, false);
    this.handLastLandmarks = lm;
    this.emitHandCommand(gesture, cls.command, cls.confidence, cls.indexAngleDeg, 'simulated');
    this.syncHandGestureUI();
  }

  private triggerEmergencyStop(): void {
    this.handEstopLatched = true;
    this.codeExecutor.stop('DỪNG KHẨN CẤP');
    this.mazeNavigator.stop();
    this.autopilotEnabled = false;
    this.syncAutopilotBtn();
    this.heldKeys.clear();
    this.virtualDrive.throttle = 0;
    this.virtualDrive.steering = 0;
    this.pose.leftRpm = 0;
    this.pose.rightRpm = 0;
    this.pose.linearVelocity = 0;
    this.pose.angularVelocity = 0;
    this.handSimulatedGesture = 'STOP';
    this.handDebouncer.force('STOP');
    this.emitHandCommand('STOP', 'STOP', 1, 0, 'emergency');
    this.syncHandGestureUI();
  }

  private emitHandCommand(
    cmd: HandGestureCommand,
    rawCommand: HandGestureCommand,
    confidence: number,
    indexAngleDeg: number,
    source: 'webcam' | 'simulated' | 'emergency'
  ): void {
    const baseMeta = HAND_GESTURE_META[cmd];
    let payload: HandGesturePayload = {
      command: cmd,
      rawCommand,
      confidence,
      linearV: baseMeta.linearV,
      angularOmega: baseMeta.angularOmega,
      leftWheelNorm: baseMeta.leftWheelNorm,
      rightWheelNorm: baseMeta.rightWheelNorm,
      throttle: baseMeta.throttle,
      steering: baseMeta.steering,
      indexAngleDeg,
      source,
      timestamp: Date.now(),
    };

    if (source !== 'emergency') {
      const w = window as unknown as {
        onHandGestureCommand?: (p: HandGesturePayload) => HandGestureOverride | void;
      };
      const applyOverride = (ov: HandGestureOverride | void) => {
        if (!ov || typeof ov !== 'object') return;
        if (ov.cancel) {
          payload = {
            ...payload,
            command: 'STOP',
            linearV: 0,
            angularOmega: 0,
            throttle: 0,
            steering: 0,
            leftWheelNorm: 0,
            rightWheelNorm: 0,
          };
          return;
        }
        if (ov.command && HAND_GESTURE_META[ov.command]) {
          const ovMeta = HAND_GESTURE_META[ov.command];
          payload = {
            ...payload,
            command: ov.command,
            linearV: ovMeta.linearV,
            angularOmega: ovMeta.angularOmega,
            throttle: ovMeta.throttle,
            steering: ovMeta.steering,
            leftWheelNorm: ovMeta.leftWheelNorm,
            rightWheelNorm: ovMeta.rightWheelNorm,
          };
        }
        if (typeof ov.throttle === 'number' && Number.isFinite(ov.throttle)) {
          payload.throttle = Math.max(-1, Math.min(1, ov.throttle));
        }
        if (typeof ov.steering === 'number' && Number.isFinite(ov.steering)) {
          payload.steering = Math.max(-1, Math.min(1, ov.steering));
        }
        if (typeof ov.throttle === 'number' || typeof ov.steering === 'number') {
          payload.leftWheelNorm = Math.max(-1, Math.min(1, payload.throttle + payload.steering));
          payload.rightWheelNorm = Math.max(-1, Math.min(1, payload.throttle - payload.steering));
        }
      };
      try {
        applyOverride(this.handOverrideHook?.(payload));
        applyOverride(w.onHandGestureCommand?.(payload));
      } catch {
        // Isolate user hook exceptions so the simulator never crashes
      }
    }

    this.handCurrentPayload = payload;

    const shouldLog =
      source === 'emergency' ||
      this.handLastLoggedCmd !== payload.command;
    if (shouldLog) {
      this.handLastLoggedCmd = payload.command;
      const now = new Date();
      const timeStr = `${String(now.getHours()).padStart(2, '0')}:${String(
        now.getMinutes()
      ).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}`;
      const srcLabel =
        source === 'emergency' ? 'E-STOP' : source === 'webcam' ? 'CAM' : 'SIM';
      this.handCommandLog.unshift({
        time: timeStr,
        cmd: payload.command,
        l: payload.leftWheelNorm,
        r: payload.rightWheelNorm,
        src: srcLabel,
      });
      if (this.handCommandLog.length > 6) {
        this.handCommandLog.length = 6;
      }
      this.renderHandCommandLog();
    }
  }

  private renderHandCommandLog(): void {
    const logEl = document.getElementById('hand-command-log');
    if (!logEl) return;
    logEl.textContent = '';
    if (this.handCommandLog.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'hand-log-item';
      empty.textContent = 'Chưa có lệnh cử chỉ nào';
      logEl.appendChild(empty);
      return;
    }
    for (const entry of this.handCommandLog) {
      const row = document.createElement('div');
      row.className = 'hand-log-item';
      const meta = HAND_GESTURE_META[entry.cmd];
      const left = document.createElement('span');
      const strong = document.createElement('strong');
      strong.textContent = `${meta.arrow} ${entry.cmd}`;
      left.appendChild(strong);
      left.appendChild(document.createTextNode(` · ${entry.src}`));
      const right = document.createElement('span');
      right.textContent = `${entry.l.toFixed(2)}/${entry.r.toFixed(2)} · ${entry.time}`;
      row.appendChild(left);
      row.appendChild(right);
      logEl.appendChild(row);
    }
  }

  private updateHandGestureFrame(nowMs: number): void {
    const canvas = document.getElementById('hand-canvas') as HTMLCanvasElement | null;
    const video = document.getElementById('hand-video') as HTMLVideoElement | null;
    const ctx = canvas?.getContext('2d') ?? null;

    if (this.handService.status.simulatedMode) {
      if (this.handSimLastFrameTs > 0) {
        const dtMs = nowMs - this.handSimLastFrameTs;
        if (dtMs > 0 && dtMs < 500) {
          this.handSimFps = Math.round(1000 / dtMs);
        }
      }
      this.handSimLastFrameTs = nowMs;
      const lm = buildSimulatedHandLandmarks(this.handSimulatedGesture, nowMs / 1000);
      const cls = classifyHandGesture(lm, false);
      const stable = this.handDebouncer.push(cls.command, nowMs);
      this.handLastLandmarks = lm;

      if (!this.handEstopLatched) {
        if (
          stable !== this.handCurrentPayload.command ||
          Math.abs(cls.confidence - this.handCurrentPayload.confidence) >= 0.05 ||
          this.handCurrentPayload.source !== 'simulated'
        ) {
          this.emitHandCommand(stable, cls.command, cls.confidence, cls.indexAngleDeg, 'simulated');
        }
      }

      if (ctx && canvas) {
        if (canvas.width !== 640 || canvas.height !== 480) {
          canvas.width = 640;
          canvas.height = 480;
        }
        const w = canvas.width;
        const h = canvas.height;
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(0, 0, w, h);
        ctx.strokeStyle = 'rgba(250, 204, 21, 0.14)';
        ctx.lineWidth = 1;
        for (let gx = 0; gx <= w; gx += 32) {
          ctx.beginPath();
          ctx.moveTo(gx, 0);
          ctx.lineTo(gx, h);
          ctx.stroke();
        }
        for (let gy = 0; gy <= h; gy += 32) {
          ctx.beginPath();
          ctx.moveTo(0, gy);
          ctx.lineTo(w, gy);
          ctx.stroke();
        }
        drawHandOverlay(
          ctx,
          w,
          h,
          lm,
          this.handCurrentPayload.command,
          this.handSkeletonVisible,
          false,
          this.handCurrentPayload.confidence,
          {
            linearV: this.handCurrentPayload.linearV,
            angularOmega: this.handCurrentPayload.angularOmega,
          }
        );
      }
    } else if (this.handService.status.cameraActive && video) {
      // Sync canvas backing size to live video dimensions to prevent distortion/black screen
      if (
        canvas &&
        video.videoWidth > 0 &&
        video.videoHeight > 0 &&
        (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight)
      ) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      const det = this.handService.detectFrame(video, nowMs);
      if (det.updated) {
        if (det.landmarks && det.landmarks.length >= 21) {
          this.handLastSeenMs = nowMs;
          this.handLastLandmarks = det.landmarks;
          const cls = classifyHandGesture(det.landmarks, true);
          const stable = this.handDebouncer.push(cls.command, nowMs);
          if (!this.handEstopLatched) {
            this.emitHandCommand(stable, cls.command, cls.confidence, cls.indexAngleDeg, 'webcam');
          }
        } else {
          this.handLastLandmarks = null;
          if (!this.handEstopLatched && nowMs - this.handLastSeenMs > HAND_LOST_STOP_MS) {
            this.handDebouncer.force('STOP', nowMs);
            if (this.handCurrentPayload.command !== 'STOP') {
              this.emitHandCommand('STOP', 'STOP', 0, 0, 'webcam');
            }
          }
        }
      } else if (
        !this.handEstopLatched &&
        this.handLastSeenMs > 0 &&
        nowMs - this.handLastSeenMs > HAND_LOST_STOP_MS &&
        this.handCurrentPayload.command !== 'STOP'
      ) {
        // Hard safety watchdog even if frame detection stalls
        this.handLastLandmarks = null;
        this.handDebouncer.force('STOP', nowMs);
        this.emitHandCommand('STOP', 'STOP', 0, 0, 'webcam');
      }

      if (ctx && canvas) {
        const w = canvas.width;
        const h = canvas.height;
        ctx.clearRect(0, 0, w, h);
        // Always draw mirrored webcam frame first before skeleton landmarks
        if (video.readyState >= 2 && video.videoWidth > 0) {
          ctx.save();
          ctx.translate(w, 0);
          ctx.scale(-1, 1);
          ctx.drawImage(video, 0, 0, w, h);
          ctx.restore();
        }
        drawHandOverlay(
          ctx,
          w,
          h,
          this.handLastLandmarks,
          this.handCurrentPayload.command,
          this.handSkeletonVisible,
          true,
          this.handCurrentPayload.confidence,
          {
            linearV: this.handCurrentPayload.linearV,
            angularOmega: this.handCurrentPayload.angularOmega,
          }
        );
      }
    } else if (ctx && canvas) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    if (nowMs - this.handLastUiSyncTs > 120) {
      this.handLastUiSyncTs = nowMs;
      this.syncHandGestureUI();
    }
  }

  private syncHandGestureUI(): void {
    const { cameraActive, simulatedMode, modelReady, modelError, cameraError, fps } =
      this.handService.status;
    const p = this.handCurrentPayload;
    const meta = HAND_GESTURE_META[p.command];
    const displayFps = simulatedMode ? this.handSimFps : fps;

    const engineStatus = document.getElementById('hand-engine-status');
    if (engineStatus) {
      if (this.handEstopLatched) {
        engineStatus.textContent = 'ĐANG KHÓA DỪNG KHẨN CẤP · Chọn cử chỉ hoặc Đặt lại';
      } else if (this.handSafetyBlockedReason) {
        engineStatus.textContent = this.handSafetyBlockedReason;
      } else if (simulatedMode) {
        engineStatus.textContent = 'Chế độ giả lập tay (6 tư thế · debounce 150ms)';
      } else if (cameraActive) {
        if (modelError) {
          engineStatus.textContent = 'Camera đang bật · MediaPipe lỗi mạng';
        } else if (modelReady) {
          engineStatus.textContent = 'Camera đang bật · Nhận diện trực tiếp (mất tay >0,8s tự dừng)';
        } else {
          engineStatus.textContent = 'Camera đang bật · Đang tải mô hình MediaPipe Hands...';
        }
      } else if (cameraError) {
        engineStatus.textContent = 'Không mở được webcam · Hãy cấp quyền camera';
      } else {
        engineStatus.textContent = 'Camera đang tắt · Bấm Bật Camera để bắt đầu';
      }
    }

    const badge = document.getElementById('hand-gesture-badge');
    if (badge) {
      badge.className = `hand-gesture-badge ${p.command.toLowerCase()}`;
      badge.textContent = `${meta.arrow} ${meta.labelVi}`;
    }

    // Top-of-camera overlay HUD (command name, FPS, camera status)
    const hudCmd = document.getElementById('hand-cam-hud-cmd');
    if (hudCmd) {
      hudCmd.className = `hand-cam-pill cmd ${p.command.toLowerCase()}`;
      hudCmd.textContent = `${meta.arrow} ${meta.labelVi}`;
    }
    const hudFps = document.getElementById('hand-cam-hud-fps');
    if (hudFps) {
      hudFps.textContent = `${displayFps} FPS`;
    }
    const hudState = document.getElementById('hand-cam-hud-state');
    if (hudState) {
      if (cameraActive) {
        hudState.className = 'hand-cam-pill state on';
        hudState.textContent = '● Đang bật';
      } else if (simulatedMode) {
        hudState.className = 'hand-cam-pill state sim';
        hudState.textContent = '● Giả lập';
      } else {
        hudState.className = 'hand-cam-pill state off';
        hudState.textContent = '● Đang tắt';
      }
    }

    const notice = document.getElementById('hand-camera-notice');
    if (notice) {
      if (cameraActive || simulatedMode) {
        if (cameraActive && modelError) {
          notice.classList.remove('hidden');
          notice.textContent = modelError;
        } else {
          notice.classList.add('hidden');
        }
      } else {
        notice.classList.remove('hidden');
        notice.textContent =
          cameraError ||
          'Bấm "Bật Camera" để mở trực tiếp webcam máy tính và vẽ khung xương 21 điểm MediaPipe Hands.';
      }
    }

    const fpsEl = document.getElementById('hand-fps-val');
    if (fpsEl) fpsEl.textContent = String(displayFps);
    const confEl = document.getElementById('hand-conf-val');
    if (confEl) confEl.textContent = `${Math.round(p.confidence * 100)}%`;
    const wheelsEl = document.getElementById('hand-wheels-val');
    if (wheelsEl) {
      const wSign = p.angularOmega > 0 ? '+' : '';
      wheelsEl.textContent = `${p.linearV.toFixed(2)} / ${wSign}${p.angularOmega.toFixed(2)}`;
    }

    const camBtn = document.getElementById('btn-hand-camera-toggle');
    const dockCamBtn = document.getElementById('btn-dock-hand-cam');
    if (camBtn) {
      camBtn.setAttribute('aria-pressed', String(cameraActive));
      camBtn.textContent = cameraActive ? 'Tắt Camera' : 'Bật Camera';
      camBtn.classList.toggle('primary', !cameraActive);
      camBtn.classList.toggle('active-run', cameraActive);
    }
    if (dockCamBtn) {
      dockCamBtn.textContent = cameraActive ? 'Tắt Camera' : 'Bật Camera';
      dockCamBtn.classList.toggle('active-run', cameraActive);
    }

    const simBtn = document.getElementById('btn-hand-sim-toggle');
    const dockSimBtn = document.getElementById('btn-dock-hand-sim');
    if (simBtn) {
      simBtn.setAttribute('aria-pressed', String(simulatedMode));
      simBtn.classList.toggle('primary', simulatedMode);
      simBtn.textContent = simulatedMode ? 'Tắt giả lập' : 'Giả lập tay';
    }
    if (dockSimBtn) {
      dockSimBtn.classList.toggle('primary', simulatedMode);
      dockSimBtn.textContent = simulatedMode ? 'Tắt giả lập' : 'Giả lập tay';
    }

    document.getElementById('hand-sim-controls')?.classList.toggle('hidden', !simulatedMode);
    document.querySelectorAll<HTMLButtonElement>('[data-sim-gesture]').forEach((btn) => {
      btn.classList.toggle(
        'active',
        btn.getAttribute('data-sim-gesture') === this.handSimulatedGesture
      );
    });
    document.querySelectorAll<HTMLButtonElement>('[data-priority-src]').forEach((btn) => {
      btn.classList.toggle(
        'active',
        btn.getAttribute('data-priority-src') === this.controlPriority
      );
    });

    const dockSummary = document.getElementById('hand-dock-summary');
    if (dockSummary) {
      const priorityLabel: Record<ControlSourcePriority, string> = {
        manual: 'Thủ công (WASD)',
        code: 'Code quỹ đạo',
        apriltag: 'AprilTag (chuyển tab để chạy)',
        hand: 'Cử chỉ tay',
      };
      dockSummary.textContent = `Ưu tiên: ${priorityLabel[this.controlPriority]} · Lệnh: ${meta.arrow} ${meta.labelVi} · Vị trí: X=${(this.pose.x * 0.1).toFixed(2)}m, Z=${(this.pose.z * 0.1).toFixed(2)}m`;
    }
  }

  private exposeDebugHook(): void {
    const w = window as unknown as Record<string, unknown>;
    w.__jetbotHand = {
      setCommandHook: (
        fn: ((payload: HandGesturePayload) => HandGestureOverride | void) | null
      ) => {
        this.handOverrideHook = typeof fn === 'function' ? fn : null;
      },
      getState: () => ({
        priority: this.controlPriority,
        estopLatched: this.handEstopLatched,
        status: { ...this.handService.status },
        payload: { ...this.handCurrentPayload },
        log: [...this.handCommandLog],
      }),
      triggerSimulatedGesture: (gesture: HandGestureCommand) =>
        this.triggerSimulatedGesture(gesture),
      setPriority: (src: ControlSourcePriority) => this.setControlPriority(src),
      emergencyStop: () => this.triggerEmergencyStop(),
    };
    w.__jetbotDebug = {
      getMode: () => this.mode,
      switchMode: (m: AppMode) => this.switchMode(m),
      getPose: () => ({ ...this.pose }),
      setPose: (x: number, z: number, heading: number) => {
        this.pose.x = x;
        this.pose.z = z;
        this.pose.heading = heading;
        this.updateRobotTransform();
        if (this.mode === 'apriltag') {
          this.jetbot.root.updateMatrixWorld(true);
          this.jetbot.fpvCameraAnchor.getWorldPosition(_fpvWorldPos);
          this.jetbot.lidarOriginAnchor.getWorldPosition(_lidarOriginWorld);
          this.mazeNavigator.updateSensors(
            this.pose,
            this.mazeScene,
            _fpvWorldPos,
            _lidarOriginWorld
          );
          this.updateAprilTagHudDom();
        }
      },
      getAprilTagTelemetry: () => ({
        tagState: {
          seen: this.mazeNavigator.tagState.seen,
          tag_id: this.mazeNavigator.tagState.tag_id,
          x_m: this.mazeNavigator.tagState.x_m,
          y_m: this.mazeNavigator.tagState.y_m,
          z_m: this.mazeNavigator.tagState.z_m,
        },
        camera: this.mazeNavigator.lastCameraResult,
        lidar: {
          frontMinM: this.mazeNavigator.lastLidarResult.frontMinM,
          obstacleStop: this.mazeNavigator.lastLidarResult.obstacleStop,
        },
        navigator: this.mazeNavigator.getStatus(),
      }),
      moveTag: (tagId: number, x: number, z: number, rotY?: number) => {
        const board = this.mazeScene.tagBoards.find((b) => b.tagId === tagId);
        if (!board) return false;
        board.group.position.set(x, 0, z);
        if (rotY !== undefined) board.group.rotation.y = rotY;
        board.group.updateWorldMatrix(true, true);
        return true;
      },
      addMazeObstacle: (x: number, z: number, kind: 'box' | 'cylinder' = 'box') =>
        this.mazeScene.addPhysicalObstacle(x, z, kind).id,
      resetMaze: () => {
        this.mazeNavigator.stop();
        this.codeExecutor.stop();
        this.codeExecutor.clearTrail();
        this.mazeScene.resetLayout();
        this.resetPoseToMazeStart();
      },
      startMaze: (runs: 1 | 3 = 1) => this.startMazeRuns(runs),
      runCode: (code: string) => {
        const input = document.getElementById('bot-code-input') as HTMLTextAreaElement | null;
        if (input) input.value = code;
        return this.runBotCodeFromText(code);
      },
      getCodeStatus: () => this.codeExecutor.getStatus(),
      getTrailStats: () => this.codeExecutor.trail.getStats(),
      toggleFullHud: (hide?: boolean) => this.toggleFullHud(hide),
      stepTicks: (count: number, dt = 0.04) => {
        for (let i = 0; i < count; i++) {
          this.stepActiveSimulation(dt);
        }
        if (this.mode === 'apriltag') {
          this.updateAprilTagHudDom();
          this.renderAprilTagFpvAndOverlay();
        }
        this.syncCodeStatusDom();
      },
    };
  }

  private stepActiveSimulation(dt: number): void {
    const driveInput = this.readCombinedDriveInput(dt);

    if (this.mode === 'apriltag') {
      this.jetbot.root.updateMatrixWorld(true);
      this.jetbot.fpvCameraAnchor.getWorldPosition(_fpvWorldPos);
      this.jetbot.lidarOriginAnchor.getWorldPosition(_lidarOriginWorld);

      if (this.codeExecutor.running) {
        this.mazeNavigator.updateSensors(
          this.pose,
          this.mazeScene,
          _fpvWorldPos,
          _lidarOriginWorld
        );
        this.pose = this.codeExecutor.step({
          mode: 'apriltag',
          pose: this.pose,
          dt,
          maze: this.mazeScene,
          frontLidarDistM: this.mazeNavigator.lastLidarResult.frontMinM,
        });
        this.updateRobotTransform();
      } else if (this.mazeNavigator.running) {
        const res = this.mazeNavigator.step(
          this.pose,
          this.mazeScene,
          dt,
          _fpvWorldPos,
          _lidarOriginWorld
        );
        this.pose = res.pose;
        this.updateRobotTransform();
      } else {
        this.mazeNavigator.updateSensors(
          this.pose,
          this.mazeScene,
          _fpvWorldPos,
          _lidarOriginWorld
        );
        // Optional manual WASD driving in Mode 05 with LIDAR <= 0.50m forward stop & red-line clamp
        if (Math.abs(driveInput.throttle) > 0.01 || Math.abs(driveInput.steering) > 0.01) {
          let vMps = driveInput.throttle * 0.45;
          if (vMps > 0 && this.mazeNavigator.lastLidarResult.obstacleStop) {
            vMps = 0;
          }
          const omega = -driveInput.steering * 1.4;
          const res = stepMazePose(this.pose, vMps, omega, dt, this.mazeScene);
          this.pose = res.pose;
          this.updateRobotTransform();
        }
      }
      return;
    }

    if (this.mode === 'hand') {
      if (this.handEstopLatched) {
        this.pose.leftRpm = 0;
        this.pose.rightRpm = 0;
        this.pose.linearVelocity = 0;
        this.pose.angularVelocity = 0;
        this.updateRobotTransform();
        return;
      }

      if (this.controlPriority === 'code') {
        if (this.codeExecutor.running) {
          this.pose = this.codeExecutor.step({
            mode: 'simulator',
            pose: this.pose,
            dt,
            simulatorObstacles: this.obstacles,
            simulatorUnitsPerMeter: 3.5,
          });
        } else {
          this.pose.leftRpm = 0;
          this.pose.rightRpm = 0;
          this.pose.linearVelocity = 0;
          this.pose.angularVelocity = 0;
        }
      } else if (this.controlPriority === 'hand') {
        let safeThrottle = this.handCurrentPayload.throttle;
        this.handSafetyBlockedReason = null;

        // Obstacle avoidance & red boundary line safety check in travel direction
        if (Math.abs(safeThrottle) > 0.01) {
          const dir = safeThrottle > 0 ? 1 : -1;
          const fx = Math.sin(this.pose.heading) * dir;
          const fz = Math.cos(this.pose.heading) * dir;
          const safeLimit = ARENA_WALL_CENTER - ARENA_WALL_THICKNESS / 2 - 1.55;
          const probeX = this.pose.x + fx * 0.9;
          const probeZ = this.pose.z + fz * 0.9;

          if (Math.abs(probeX) > safeLimit || Math.abs(probeZ) > safeLimit) {
            safeThrottle = 0;
            this.handSafetyBlockedReason = 'An toàn: Dừng trước vạch đỏ giới hạn';
          } else {
            for (const obs of this.obstacles) {
              const rx = obs.x - this.pose.x;
              const rz = obs.z - this.pose.z;
              const along = rx * fx + rz * fz;
              const lateral = Math.abs(rx * -fz + rz * fx);
              const obsHalf = Math.max(obs.width, obs.depth) * 0.5;
              if (along > 0 && along < obsHalf + 1.85 && lateral < obsHalf + 1.1) {
                safeThrottle = 0;
                this.handSafetyBlockedReason = 'An toàn: Dừng tránh vật cản phía trước/sau';
                break;
              }
            }
          }
        }

        const handDrive: DriveInput = {
          throttle: safeThrottle,
          steering: this.handCurrentPayload.steering,
          speedMultiplier: 1.0,
        };
        const result = stepDifferentialDrive(
          this.pose,
          handDrive,
          dt,
          this.obstacles
        );
        this.pose = result.pose;
      } else if (this.controlPriority === 'manual') {
        const result = stepDifferentialDrive(
          this.pose,
          driveInput,
          dt,
          this.obstacles
        );
        this.pose = result.pose;
      } else {
        // 'apriltag' priority selected inside Mode 5: hold stationary safely
        this.pose.leftRpm = 0;
        this.pose.rightRpm = 0;
        this.pose.linearVelocity = 0;
        this.pose.angularVelocity = 0;
      }
      this.updateRobotTransform();
      return;
    }

    if (this.mode === 'simulator') {
      const prevX = this.pose.x;
      const prevZ = this.pose.z;

      if (this.codeExecutor.running) {
        // Cancel code execution if user grabs manual keyboard/gamepad controls
        if (
          Math.abs(driveInput.throttle) > 0.05 ||
          Math.abs(driveInput.steering) > 0.05
        ) {
          this.codeExecutor.stop('Đã dừng (người dùng điều khiển tay)');
        } else {
          this.pose = this.codeExecutor.step({
            mode: 'simulator',
            pose: this.pose,
            dt,
            simulatorObstacles: this.obstacles,
            simulatorUnitsPerMeter: 3.5,
          });
        }
      } else {
        const result = stepDifferentialDrive(
          this.pose,
          driveInput,
          dt,
          this.obstacles
        );
        this.pose = result.pose;
        if (result.collided && driveInput.throttle !== 0) {
          this.arenaAutopilot.reset();
        }
      }

      if (this.simCameraPreset === 'cam4') {
        // CAM 4: Rover Chase View smoothly tracks behind the robot's heading
        const chaseX = this.pose.x - Math.sin(this.pose.heading) * 4.8;
        const chaseZ = this.pose.z - Math.cos(this.pose.heading) * 4.8;
        const lookX = this.pose.x + Math.sin(this.pose.heading) * 2.2;
        const lookZ = this.pose.z + Math.cos(this.pose.heading) * 2.2;
        const lerpAlpha = 1 - Math.exp(-6.5 * dt);
        this.camera.position.x = THREE.MathUtils.lerp(this.camera.position.x, chaseX, lerpAlpha);
        this.camera.position.y = THREE.MathUtils.lerp(this.camera.position.y, 2.6, lerpAlpha);
        this.camera.position.z = THREE.MathUtils.lerp(this.camera.position.z, chaseZ, lerpAlpha);
        this.controls.target.x = THREE.MathUtils.lerp(this.controls.target.x, lookX, lerpAlpha);
        this.controls.target.y = THREE.MathUtils.lerp(this.controls.target.y, 0.85, lerpAlpha);
        this.controls.target.z = THREE.MathUtils.lerp(this.controls.target.z, lookZ, lerpAlpha);
      }
      this.updateRobotTransform();
    }
  }

  private updateHotspotScreenProjections(): void {
    // Numbered pins are intentionally disabled in Showroom (replaced by hover emissive highlight)
    return;
  }

  private _unusedKeepProjHelper(): void {
    if (this.mode !== 'showroom') return;
    const halfW = window.innerWidth / 2;
    const halfH = window.innerHeight / 2;

    for (const hs of JETBOT_HOTSPOTS) {
      const pin = this.hotspotPinEls.get(hs.id);
      if (!pin) continue;

      if (hs.partKey === 'rplidarAssy' && !this.lidarTierVisible) {
        pin.style.display = 'none';
        continue;
      }

      _projVec.set(hs.position[0], hs.position[1], hs.position[2]);
      _projVec.project(this.camera);

      if (_projVec.z > 1) {
        pin.style.display = 'none';
        continue;
      }

      const sx = _projVec.x * halfW + halfW;
      const sy = -_projVec.y * halfH + halfH;
      pin.style.display = 'inline-flex';
      pin.style.left = `${sx}px`;
      pin.style.top = `${sy}px`;
    }
  }

  private updateSimStatusBar(): void {
    const el = document.getElementById('sim-status-bar');
    if (!el) return;
    const base = `Vị trí: X=${(this.pose.x * 0.1).toFixed(2)}m, Z=${(this.pose.z * 0.1).toFixed(2)}m · Tốc độ: ${this.pose.linearVelocity.toFixed(2)} m/s · Vật cản: ${this.obstacles.length}`;
    el.textContent = this.selectedSimObstacle
      ? `${base} · Đang chọn vật cản (Kéo di chuyển · R xoay 90° · Del xóa)`
      : `${base} · Kéo vật cản trên sàn để di chuyển`;
  }

  private renderQuadSplitView(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const halfW = Math.floor(w / 2);
    const halfH = Math.floor(h / 2);
    const paneAspect = halfW / Math.max(1, halfH);

    // CAM 1: Perspective (3D) - Top Left
    const c1 = this.quadCameras[0];
    c1.aspect = paneAspect;
    c1.position.set(16.5, 13.8, 16.5);
    c1.lookAt(0, 0.4, 0);
    c1.updateProjectionMatrix();

    // CAM 2: Top-Down (Plan View) - Top Right
    const c2 = this.quadCameras[1];
    c2.aspect = paneAspect;
    c2.position.set(0, 31.5, 0.01);
    c2.lookAt(0, 0, 0);
    c2.updateProjectionMatrix();

    // CAM 3: Front-Side Elevation - Bottom Left
    const c3 = this.quadCameras[2];
    c3.aspect = paneAspect;
    c3.position.set(0, 4.3, -17.5);
    c3.lookAt(0, 1.0, 1.5);
    c3.updateProjectionMatrix();

    // CAM 4: Rover Chase View - Bottom Right
    const c4 = this.quadCameras[3];
    c4.aspect = paneAspect;
    const hx = Math.sin(this.pose.heading);
    const hz = Math.cos(this.pose.heading);
    c4.position.set(this.pose.x - hx * 4.8, 2.6, this.pose.z - hz * 4.8);
    c4.lookAt(this.pose.x + hx * 2.2, 0.85, this.pose.z + hz * 2.2);
    c4.updateProjectionMatrix();

    this.renderer.setScissorTest(true);
    const panes: Array<[THREE.PerspectiveCamera, number, number, number, number]> = [
      [c1, 0, halfH, halfW, h - halfH],
      [c2, halfW, halfH, w - halfW, h - halfH],
      [c3, 0, 0, halfW, halfH],
      [c4, halfW, 0, w - halfW, halfH],
    ];
    for (const [cam, vx, vy, vw, vh] of panes) {
      this.renderer.setViewport(vx, vy, vw, vh);
      this.renderer.setScissor(vx, vy, vw, vh);
      this.renderer.render(this.scene, cam);
    }
    this.renderer.setScissorTest(false);
  }

  private startRenderLoop(): void {
    const afterDraw = (cb: () => void) => {
      const gl = this.renderer.getContext() as WebGL2RenderingContext;
      if (gl && typeof gl.fenceSync === 'function') {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        const poll = () => {
          const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
          if (state === gl.UNSIGNALED) {
            window.setTimeout(poll, 5);
          } else {
            if (sync) gl.deleteSync(sync);
            requestAnimationFrame(cb);
          }
        };
        window.setTimeout(poll, 5);
      } else {
        requestAnimationFrame(cb);
      }
    };

    const tick = () => {
      const rawDt = this.clock.getDelta();
      const dt = Math.min(rawDt, 0.05);
      this.elapsedTotal += dt;
      this.frameCounter++;

      // Continuous rotation of Jetson Nano PWM Fan & RPLIDAR A1 Turret + Belt Pulley when powered
      if (this.powerOn) {
        this.jetbot.animatable.fanImpeller.rotation.y -= dt * 18.0;
        if (this.lidarScanEnabled) {
          const scanDt = Math.min(rawDt, 0.1);
          this.jetbot.animatable.rplidarTurret.rotation.y -= scanDt * 4.5;
          this.jetbot.animatable.rplidarPulley.rotation.y -= scanDt * 4.5 * 4;
        }
      }

      // Update Exploded View layer offsets smoothly
      this.updateExplodedGroups(dt);

      // Step driving, AprilTag Maze, or Code Drawer physics
      this.stepActiveSimulation(dt);

      if (this.mode === 'simulator') {
        if (this.lidarScanEnabled && this.powerOn) {
          this.performLidarScanAndDrawRadar();
        }
        if (this.frameCounter % 2 === 0) {
          this.renderFpvCameraPiP();
          this.updateSimStatusBar();
          this.syncCodeStatusDom();
        }
      } else if (this.mode === 'apriltag') {
        if (this.frameCounter % 2 === 0) {
          this.renderAprilTagFpvAndOverlay();
          this.updateAprilTagHudDom();
          this.syncCodeStatusDom();
        }
      } else if (this.mode === 'hand') {
        this.updateHandGestureFrame(performance.now());
        if (this.lidarScanEnabled && this.powerOn) {
          this.performLidarScanAndDrawRadar();
        }
        if (this.frameCounter % 2 === 0) {
          this.syncCodeStatusDom();
        }
      }

      // Update 3D OLED CanvasTexture at ~10Hz
      if (this.frameCounter % 6 === 0) {
        const telemetry = computeTelemetry(
          this.pose,
          this.lidarScanEnabled,
          this.powerOn,
          this.elapsedTotal
        );
        this.jetbot.updateOledScreen(telemetry);
      }

      this.controls.update();

      if (this.mode === 'simulator' && this.simCameraPreset === 'quad') {
        this.renderQuadSplitView();
      } else {
        this.renderer.setScissorTest(false);
        this.renderer.setViewport(0, 0, window.innerWidth, window.innerHeight);
        this.renderer.render(this.scene, this.camera);
      }
      this.updateHotspotScreenProjections();

      if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        requestAnimationFrame(tick);
      }
    };

    requestAnimationFrame(tick);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  new JetBotWebApp();
});
