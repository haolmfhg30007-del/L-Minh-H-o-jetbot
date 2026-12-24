export type HandGestureCommand =
  | 'STOP'
  | 'FORWARD'
  | 'TURN_LEFT'
  | 'TURN_RIGHT'
  | 'BACKWARD'
  | 'SPIN';

export type ControlSourcePriority = 'manual' | 'code' | 'apriltag' | 'hand';

export interface HandLandmark {
  x: number;
  y: number;
  z?: number;
}

export interface HandGestureClassification {
  command: HandGestureCommand;
  confidence: number;
  indexAngleDeg: number;
  extendedCount: number;
  fingers: {
    thumb: boolean;
    index: boolean;
    middle: boolean;
    ring: boolean;
    pinky: boolean;
  };
}

export interface HandGesturePayload {
  command: HandGestureCommand;
  rawCommand: HandGestureCommand;
  confidence: number;
  linearV: number; // m/s (exact spec: -0.16, 0, +0.08, +0.16)
  angularOmega: number; // rad/s (exact spec: -0.08, 0, +0.08)
  leftWheelNorm: number;
  rightWheelNorm: number;
  throttle: number;
  steering: number;
  indexAngleDeg: number;
  source: 'webcam' | 'simulated' | 'emergency';
  timestamp: number;
}

export interface HandGestureOverride {
  command?: HandGestureCommand;
  throttle?: number;
  steering?: number;
  cancel?: boolean;
}

export interface HandDriveMapping {
  linearV: number; // m/s spec
  angularOmega: number; // rad/s spec
  throttle: number; // simulator normalized input [-1, 1]
  steering: number; // simulator normalized input [-1, 1] (negative = turn left / +omega)
  leftWheelNorm: number;
  rightWheelNorm: number;
  labelVi: string;
  arrow: string;
  color: string;
  descriptionVi: string;
}

/**
 * Exact 6-gesture static mapping table per specification:
 * - STOP       (0 fingers / fist): v =  0.00, omega =  0.00
 * - FORWARD    (1 index finger)  : v = +0.16, omega =  0.00
 * - TURN_LEFT  (2 fingers / V)   : v = +0.08, omega = +0.08
 * - TURN_RIGHT (3 fingers)       : v = +0.08, omega = -0.08
 * - BACKWARD   (5 fingers / open): v = -0.16, omega =  0.00
 * - SPIN       (Shaka: thumb+pinky): v = 0.00, omega = +0.08
 */
export const HAND_GESTURE_META: Record<HandGestureCommand, HandDriveMapping> = {
  STOP: {
    linearV: 0,
    angularOmega: 0,
    throttle: 0,
    steering: 0,
    leftWheelNorm: 0,
    rightWheelNorm: 0,
    labelVi: 'DỪNG',
    arrow: '■',
    color: '#dc2626',
    descriptionVi: 'Nắm tay (0 ngón duỗi) hoặc tư thế không khớp',
  },
  FORWARD: {
    linearV: 0.16,
    angularOmega: 0,
    throttle: 0.62,
    steering: 0,
    leftWheelNorm: 0.62,
    rightWheelNorm: 0.62,
    labelVi: 'ĐI THẲNG',
    arrow: '↑',
    color: '#16a34a',
    descriptionVi: '1 ngón trỏ duỗi (giữa/áp út/út gập)',
  },
  TURN_LEFT: {
    linearV: 0.08,
    angularOmega: 0.08,
    throttle: 0.31,
    steering: -0.52,
    leftWheelNorm: -0.21,
    rightWheelNorm: 0.83,
    labelVi: 'QUẸO TRÁI',
    arrow: '↖',
    color: '#d97706',
    descriptionVi: '2 ngón chữ V (trỏ + giữa duỗi; áp út + út gập)',
  },
  TURN_RIGHT: {
    linearV: 0.08,
    angularOmega: -0.08,
    throttle: 0.31,
    steering: 0.52,
    leftWheelNorm: 0.83,
    rightWheelNorm: -0.21,
    labelVi: 'QUẸO PHẢI',
    arrow: '↗',
    color: '#ca8a04',
    descriptionVi: '3 ngón (trỏ + giữa + áp út duỗi; út gập)',
  },
  BACKWARD: {
    linearV: -0.16,
    angularOmega: 0,
    throttle: -0.62,
    steering: 0,
    leftWheelNorm: -0.62,
    rightWheelNorm: -0.62,
    labelVi: 'ĐI LÙI',
    arrow: '↓',
    color: '#0284c7',
    descriptionVi: 'Xòe cả bàn tay (đủ 5 ngón duỗi)',
  },
  SPIN: {
    linearV: 0,
    angularOmega: 0.08,
    throttle: 0,
    steering: -0.65,
    leftWheelNorm: -0.65,
    rightWheelNorm: 0.65,
    labelVi: 'XOAY VÒNG',
    arrow: '↻',
    color: '#9333ea',
    descriptionVi: 'Shaka (cái + út duỗi; 3 ngón giữa gập)',
  },
};

/** Standard 21-point MediaPipe hand skeleton connections. */
export const HAND_SKELETON_CONNECTIONS: ReadonlyArray<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

/** Lost-hand safety timeout (ms): stop JetBot if hand disappears > 0.8s. */
export const HAND_LOST_STOP_MS = 800;

/** Default gesture debounce duration (ms). */
export const HAND_DEBOUNCE_MS = 150;

function dist2D(a: HandLandmark, b: HandLandmark): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Rotation-invariant 21-point MediaPipe hand gesture classifier.
 *
 * Finger extension rule (robust against hand tilt):
 * - Index, Middle, Ring, Pinky: dist(tip [8,12,16,20], wrist [0]) > dist(pip [6,10,14,18], wrist [0])
 * - Thumb: dist(tip [4], pinky_mcp [17]) > dist(ip [3], pinky_mcp [17])
 *
 * 6 static poses:
 * - 0 fingers (fist)             -> STOP       (v =  0.00, omega =  0.00)
 * - 1 finger (index)             -> FORWARD    (v = +0.16, omega =  0.00)
 * - 2 fingers (index + middle)   -> TURN_LEFT  (v = +0.08, omega = +0.08)
 * - 3 fingers (idx+mid+ring)     -> TURN_RIGHT (v = +0.08, omega = -0.08)
 * - 5 fingers (open palm)        -> BACKWARD   (v = -0.16, omega =  0.00)
 * - Shaka (thumb + pinky only)   -> SPIN       (v =  0.00, omega = +0.08)
 * - Anything else (e.g. 4 fingers) -> STOP     (safety fallback)
 */
export function classifyHandGesture(
  landmarks: readonly HandLandmark[] | null | undefined,
  mirrored = true
): HandGestureClassification {
  const stopResult: HandGestureClassification = {
    command: 'STOP',
    confidence: 0,
    indexAngleDeg: 0,
    extendedCount: 0,
    fingers: { thumb: false, index: false, middle: false, ring: false, pinky: false },
  };
  if (!landmarks || landmarks.length < 21) return stopResult;

  const wrist = landmarks[0];
  const thumbIp = landmarks[3];
  const thumbTip = landmarks[4];
  const indexMcp = landmarks[5];
  const indexPip = landmarks[6];
  const indexTip = landmarks[8];
  const middlePip = landmarks[10];
  const middleTip = landmarks[12];
  const ringPip = landmarks[14];
  const ringTip = landmarks[16];
  const pinkyMcp = landmarks[17];
  const pinkyPip = landmarks[18];
  const pinkyTip = landmarks[20];

  // Exact rotation-invariant distance tests
  const index = dist2D(indexTip, wrist) > dist2D(indexPip, wrist);
  const middle = dist2D(middleTip, wrist) > dist2D(middlePip, wrist);
  const ring = dist2D(ringTip, wrist) > dist2D(ringPip, wrist);
  const pinky = dist2D(pinkyTip, wrist) > dist2D(pinkyPip, wrist);
  const thumb = dist2D(thumbTip, pinkyMcp) > dist2D(thumbIp, pinkyMcp);

  const fingers = { thumb, index, middle, ring, pinky };
  const extendedCount =
    (thumb ? 1 : 0) +
    (index ? 1 : 0) +
    (middle ? 1 : 0) +
    (ring ? 1 : 0) +
    (pinky ? 1 : 0);

  // Screen-space angle of index finger for display / HUD arrow
  const rawDx = indexTip.x - indexMcp.x;
  const dx = mirrored ? -rawDx : rawDx;
  const dy = indexTip.y - indexMcp.y;
  const indexAngleDeg = Math.round((Math.atan2(dx, -dy) * 180) / Math.PI);

  // 1) Fist (0 fingers extended) -> STOP
  if (!thumb && !index && !middle && !ring && !pinky) {
    return {
      command: 'STOP',
      confidence: 0.94,
      indexAngleDeg,
      extendedCount,
      fingers,
    };
  }

  // 2) Open palm (all 5 fingers extended) -> BACKWARD
  if (thumb && index && middle && ring && pinky) {
    return {
      command: 'BACKWARD',
      confidence: 0.95,
      indexAngleDeg,
      extendedCount,
      fingers,
    };
  }

  // 3) Shaka (thumb + pinky extended, 3 middle fingers folded) -> SPIN
  if (thumb && pinky && !index && !middle && !ring) {
    return {
      command: 'SPIN',
      confidence: 0.93,
      indexAngleDeg,
      extendedCount,
      fingers,
    };
  }

  // 4) 1 finger (index extended, middle/ring/pinky folded, thumb folded) -> FORWARD
  if (!thumb && index && !middle && !ring && !pinky) {
    return {
      command: 'FORWARD',
      confidence: 0.94,
      indexAngleDeg,
      extendedCount,
      fingers,
    };
  }

  // 5) 2 fingers (V-sign: index + middle extended, ring/pinky folded, thumb folded) -> TURN_LEFT
  if (!thumb && index && middle && !ring && !pinky) {
    return {
      command: 'TURN_LEFT',
      confidence: 0.93,
      indexAngleDeg,
      extendedCount,
      fingers,
    };
  }

  // 6) 3 fingers (index + middle + ring extended, pinky folded, thumb folded) -> TURN_RIGHT
  if (!thumb && index && middle && ring && !pinky) {
    return {
      command: 'TURN_RIGHT',
      confidence: 0.92,
      indexAngleDeg,
      extendedCount,
      fingers,
    };
  }

  // Safety fallback: unmatched poses (e.g. 4 fingers) -> STOP
  return {
    command: 'STOP',
    confidence: 0.35,
    indexAngleDeg,
    extendedCount,
    fingers,
  };
}

/**
 * Time-based debouncer (default ~150 ms): prevents flickering between poses.
 * A new gesture only commits after staying identical continuously for `debounceMs`.
 */
export class GestureDebouncer {
  private stable: HandGestureCommand = 'STOP';
  private pending: HandGestureCommand = 'STOP';
  private pendingSinceMs: number | null = null;
  private readonly debounceMs: number;

  constructor(debounceMs = HAND_DEBOUNCE_MS) {
    this.debounceMs = Math.max(0, Math.min(1000, debounceMs));
  }

  public push(raw: HandGestureCommand, nowMs = Date.now()): HandGestureCommand {
    if (raw !== this.pending || this.pendingSinceMs === null) {
      this.pending = raw;
      this.pendingSinceMs = nowMs;
    }
    if (nowMs - this.pendingSinceMs >= this.debounceMs) {
      this.stable = this.pending;
    }
    return this.stable;
  }

  public getStable(): HandGestureCommand {
    return this.stable;
  }

  public getPendingMs(nowMs = Date.now()): number {
    if (this.pendingSinceMs === null) return 0;
    return Math.max(0, nowMs - this.pendingSinceMs);
  }

  public force(cmd: HandGestureCommand, nowMs = Date.now()): void {
    this.stable = cmd;
    this.pending = cmd;
    this.pendingSinceMs = nowMs;
  }

  public reset(): void {
    this.stable = 'STOP';
    this.pending = 'STOP';
    this.pendingSinceMs = null;
  }
}

/**
 * Generates geometrically accurate 21-point hand landmarks for all 6 static poses
 * in the optional "Chế độ giả lập tay" fallback mode.
 */
export function buildSimulatedHandLandmarks(
  command: HandGestureCommand,
  tSec = 0
): HandLandmark[] {
  const sway = Math.sin(tSec * 2.2) * 0.015;
  let thumbExt = false;
  let indexExt = false;
  let middleExt = false;
  let ringExt = false;
  let pinkyExt = false;
  let rotRad = sway;

  if (command === 'FORWARD') {
    indexExt = true;
  } else if (command === 'TURN_LEFT') {
    indexExt = true;
    middleExt = true;
  } else if (command === 'TURN_RIGHT') {
    indexExt = true;
    middleExt = true;
    ringExt = true;
  } else if (command === 'BACKWARD') {
    thumbExt = true;
    indexExt = true;
    middleExt = true;
    ringExt = true;
    pinkyExt = true;
  } else if (command === 'SPIN') {
    thumbExt = true;
    pinkyExt = true;
    rotRad = Math.sin(tSec * 3.0) * 0.14;
  } else {
    // STOP fist
    rotRad = sway * 0.4;
  }

  // Note: carefully crafted so dist(tip, wrist) > dist(pip, wrist) strictly holds for extended
  // and dist(tip, wrist) < dist(pip, wrist) strictly holds for folded;
  // for thumb: dist(tip[4], pinkyMcp[17]) > dist(ip[3], pinkyMcp[17]) when extended, and < when folded.
  const basePts: Array<[number, number]> = [
    [0.0, 0.22], // 0: wrist
    // Thumb (1..4)
    [-0.08, 0.14],
    [-0.13, 0.06],
    thumbExt ? [-0.21, 0.01] : [-0.02, 0.06], // 3: ip
    thumbExt ? [-0.30, -0.02] : [0.04, 0.03], // 4: tip (closer to pinky MCP [0.095, 0.01] when folded!)
    // Index (5..8)
    [-0.075, -0.02],
    indexExt ? [-0.085, -0.14] : [-0.085, -0.04], // 6: pip
    indexExt ? [-0.095, -0.24] : [-0.075, 0.04],
    indexExt ? [-0.105, -0.34] : [-0.065, 0.09], // 8: tip
    // Middle (9..12)
    [-0.015, -0.035],
    middleExt ? [-0.012, -0.16] : [-0.015, -0.045], // 10: pip
    middleExt ? [-0.008, -0.27] : [-0.012, 0.04],
    middleExt ? [-0.005, -0.37] : [-0.01, 0.095], // 12: tip
    // Ring (13..16)
    [0.045, -0.02],
    ringExt ? [0.052, -0.14] : [0.045, -0.035], // 14: pip
    ringExt ? [0.058, -0.24] : [0.042, 0.04],
    ringExt ? [0.065, -0.33] : [0.038, 0.095], // 16: tip
    // Pinky (17..20)
    [0.095, 0.01], // 17: pinky MCP
    pinkyExt ? [0.12, -0.09] : [0.092, -0.01], // 18: pip
    pinkyExt ? [0.145, -0.17] : [0.086, 0.055],
    pinkyExt ? [0.17, -0.25] : [0.078, 0.10], // 20: tip
  ];

  const cx = 0.5;
  const cy = 0.58;
  const cos = Math.cos(rotRad);
  const sin = Math.sin(rotRad);

  return basePts.map(([px, py]) => {
    const lx = px;
    const ly = py - 0.05;
    const rx = lx * cos - ly * sin;
    const ry = lx * sin + ly * cos;
    return {
      x: cx + rx,
      y: cy + ry,
      z: 0,
    };
  });
}

export interface CoverTransform {
  drawW: number;
  drawH: number;
  offsetX: number;
  offsetY: number;
}

/**
 * Computes exact CSS `object-fit: cover` crop mapping so normalized MediaPipe
 * landmarks align pixel-for-pixel with the mirrored video frame.
 */
export function computeCoverTransform(
  videoWidth: number,
  videoHeight: number,
  canvasWidth: number,
  canvasHeight: number
): CoverTransform {
  if (videoWidth <= 0 || videoHeight <= 0 || canvasWidth <= 0 || canvasHeight <= 0) {
    return { drawW: canvasWidth, drawH: canvasHeight, offsetX: 0, offsetY: 0 };
  }
  const videoRatio = videoWidth / videoHeight;
  const canvasRatio = canvasWidth / canvasHeight;
  if (videoRatio > canvasRatio) {
    const drawH = canvasHeight;
    const drawW = canvasHeight * videoRatio;
    return { drawW, drawH, offsetX: (canvasWidth - drawW) / 2, offsetY: 0 };
  }
  const drawW = canvasWidth;
  const drawH = canvasWidth / videoRatio;
  return { drawW, drawH, offsetX: 0, offsetY: (canvasHeight - drawH) / 2 };
}

export interface DrawHandOverlayOptions {
  videoWidth?: number;
  videoHeight?: number;
  linearV?: number;
  angularOmega?: number;
}

/**
 * Draws the 21-point MediaPipe hand skeleton directly over the mirrored canvas image:
 * - Bright cyan / neon green connectors with high-contrast dark casing
 * - Prominent red / yellow 21 landmark dots (larger on active fingertips)
 * - Unmirrored readable bottom-left status pill showing command + v/ω
 */
export function drawHandOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  landmarks: readonly HandLandmark[] | null,
  command: HandGestureCommand,
  showSkeleton: boolean,
  mirrored: boolean,
  confidence: number,
  options?: DrawHandOverlayOptions
): void {
  const meta = HAND_GESTURE_META[command];
  const scale = Math.max(0.75, width / 320);

  if (showSkeleton && landmarks && landmarks.length >= 21) {
    const cover = computeCoverTransform(
      options?.videoWidth ?? 0,
      options?.videoHeight ?? 0,
      width,
      height
    );
    const toX = (p: HandLandmark) => {
      const nx = mirrored ? 1 - p.x : p.x;
      return cover.offsetX + nx * cover.drawW;
    };
    const toY = (p: HandLandmark) => cover.offsetY + p.y * cover.drawH;

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    ctx.strokeStyle = 'rgba(2, 6, 23, 0.78)';
    ctx.lineWidth = 4.6 * scale;
    ctx.beginPath();
    for (const [a, b] of HAND_SKELETON_CONNECTIONS) {
      ctx.moveTo(toX(landmarks[a]), toY(landmarks[a]));
      ctx.lineTo(toX(landmarks[b]), toY(landmarks[b]));
    }
    ctx.stroke();

    ctx.strokeStyle = '#06b6d4';
    ctx.lineWidth = 2.8 * scale;
    ctx.stroke();

    ctx.strokeStyle = '#4ade80';
    ctx.lineWidth = 1.4 * scale;
    ctx.stroke();

    for (let i = 0; i < 21; i++) {
      const px = toX(landmarks[i]);
      const py = toY(landmarks[i]);
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      const radius = (isTip ? 4.6 : 3.2) * scale;

      ctx.beginPath();
      ctx.arc(px, py, radius + 1.0 * scale, 0, Math.PI * 2);
      ctx.fillStyle = '#020617';
      ctx.fill();

      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? '#ef4444' : '#dc2626';
      ctx.fill();

      ctx.lineWidth = (isTip ? 1.8 : 1.2) * scale;
      ctx.strokeStyle = '#facc15';
      ctx.stroke();
    }

    ctx.restore();
  }

  // Bottom-left compact readable readout pill (never mirrored backwards)
  ctx.save();
  const vStr = (options?.linearV ?? meta.linearV).toFixed(2);
  const wVal = options?.angularOmega ?? meta.angularOmega;
  const wStr = `${wVal > 0 ? '+' : ''}${wVal.toFixed(2)}`;
  const pillText = `${meta.arrow} ${meta.labelVi}  ·  v=${vStr} ω=${wStr}  ·  ${Math.round(confidence * 100)}%`;
  ctx.font = `700 ${Math.round(10.5 * scale)}px "IBM Plex Mono", monospace`;
  const tw = Math.min(width - 20 * scale, ctx.measureText(pillText).width + 18 * scale);
  const ph = 22 * scale;
  const px = 10 * scale;
  const py = height - ph - 8 * scale;
  ctx.fillStyle = 'rgba(2, 6, 23, 0.86)';
  ctx.beginPath();
  ctx.roundRect(px, py, tw, ph, 5 * scale);
  ctx.fill();
  ctx.strokeStyle = meta.color;
  ctx.lineWidth = 1.4 * scale;
  ctx.stroke();
  ctx.fillStyle = '#f8fafc';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(pillText, px + 9 * scale, py + ph / 2 + 0.5, tw - 16 * scale);
  ctx.restore();
}

export interface HandCameraStatus {
  cameraActive: boolean;
  simulatedMode: boolean;
  modelReady: boolean;
  modelError: string | null;
  cameraError: string | null;
  fps: number;
}

const MEDIAPIPE_WASM_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.34/wasm';
const HAND_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

function waitForLoadedMetadata(videoEl: HTMLVideoElement): Promise<void> {
  if (videoEl.readyState >= 1 && videoEl.videoWidth > 0) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      videoEl.onloadedmetadata = null;
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(done, 3000);
    videoEl.onloadedmetadata = done;
  });
}

/**
 * Self-contained webcam + MediaPipe HandLandmarker service with:
 * - explicit user opt-in only
 * - black-frame prevention (wait for onloadedmetadata before play & frame send)
 * - safe CPU fallback when GPU delegate fails
 * - clear Vietnamese error messages on permission/hardware/busy failures
 */
export class HandGestureCameraService {
  private stream: MediaStream | null = null;
  private landmarker: {
    detectForVideo: (
      video: HTMLVideoElement,
      timestampMs: number
    ) => { landmarks?: HandLandmark[][] };
    close?: () => void;
  } | null = null;
  private modelLoading: Promise<void> | null = null;
  private lastVideoTime = -1;
  private fpsSamples: number[] = [];
  private lastFrameTs = 0;

  public status: HandCameraStatus = {
    cameraActive: false,
    simulatedMode: false,
    modelReady: false,
    modelError: null,
    cameraError: null,
    fps: 0,
  };

  public async listCameras(): Promise<MediaDeviceInfo[]> {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((d) => d.kind === 'videoinput');
    } catch {
      return [];
    }
  }

  public async ensureModelLoaded(): Promise<boolean> {
    if (this.status.modelReady && this.landmarker) return true;
    if (this.modelLoading) {
      await this.modelLoading;
      return this.status.modelReady;
    }
    this.modelLoading = (async () => {
      try {
        const vision = await import('@mediapipe/tasks-vision');
        const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN);
        const lm = await vision.HandLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath: HAND_LANDMARKER_MODEL_URL,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 1,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
        this.landmarker = lm as unknown as typeof this.landmarker;
        this.status.modelReady = true;
        this.status.modelError = null;
      } catch (err) {
        try {
          const vision = await import('@mediapipe/tasks-vision');
          const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN);
          const lm = await vision.HandLandmarker.createFromOptions(fileset, {
            baseOptions: {
              modelAssetPath: HAND_LANDMARKER_MODEL_URL,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numHands: 1,
            minHandDetectionConfidence: 0.55,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          });
          this.landmarker = lm as unknown as typeof this.landmarker;
          this.status.modelReady = true;
          this.status.modelError = null;
        } catch (cpuErr) {
          this.status.modelReady = false;
          this.status.modelError =
            cpuErr instanceof Error
              ? 'Không tải được mô hình MediaPipe Hands (mất mạng hoặc bị chặn). Hãy bấm "Giả lập tay" để thử nghiệm.'
              : err instanceof Error
                ? err.message
                : 'Không tải được mô hình MediaPipe Hands.';
        }
      } finally {
        this.modelLoading = null;
      }
    })();
    await this.modelLoading;
    return this.status.modelReady;
  }

  public onStreamEnded?: () => void;

  public async startCamera(
    videoEl: HTMLVideoElement,
    deviceId?: string
  ): Promise<{ ok: boolean; error?: string }> {
    this.stopCamera(videoEl);
    this.status.cameraError = null;

    if (!navigator.mediaDevices?.getUserMedia) {
      const msg =
        'Trình duyệt chưa hỗ trợ webcam (cần HTTPS hoặc localhost). Hãy mở trang bằng tab mới trên Chrome/Edge hoặc dùng nút Giả lập tay.';
      this.status.cameraError = msg;
      return { ok: false, error: msg };
    }

    // Check whether the hosting iframe's Permissions-Policy allows camera
    const docPolicy = (
      document as unknown as {
        permissionsPolicy?: { allowsFeature?: (feature: string) => boolean };
        featurePolicy?: { allowsFeature?: (feature: string) => boolean };
      }
    );
    const allowsCamera =
      docPolicy.permissionsPolicy?.allowsFeature?.('camera') ??
      docPolicy.featurePolicy?.allowsFeature?.('camera') ??
      true;

    if (!allowsCamera) {
      const msg =
        'Khung xem trước (iframe) đang chặn quyền camera dù trình duyệt đã cho phép. Hãy tải lại trang (F5) hoặc mở ứng dụng ở tab trình duyệt mới rồi bấm Bật Camera.';
      this.status.cameraError = msg;
      return { ok: false, error: msg };
    }

    const attempts: MediaStreamConstraints[] = [];
    if (deviceId) {
      attempts.push({
        video: { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      attempts.push({
        video: { deviceId: { ideal: deviceId } },
        audio: false,
      });
    } else {
      attempts.push({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
    }
    attempts.push({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    attempts.push({
      video: true,
      audio: false,
    });

    let lastErr: unknown = null;
    for (const constraints of attempts) {
      try {
        this.stream = await navigator.mediaDevices.getUserMedia(constraints);
        lastErr = null;
        break;
      } catch (err) {
        lastErr = err;
        const errName = err instanceof DOMException ? err.name : '';
        // Permission denied or camera busy will not succeed with looser constraints
        if (
          errName === 'NotAllowedError' ||
          errName === 'PermissionDeniedError' ||
          errName === 'SecurityError' ||
          errName === 'NotReadableError' ||
          errName === 'TrackStartError'
        ) {
          break;
        }
      }
    }

    if (!this.stream) {
      this.stopCamera(videoEl);
      const name = lastErr instanceof DOMException ? lastErr.name : '';
      const detail = name ? ` (${name})` : '';
      let msg = `Không thể mở webcam${detail}. Hãy kiểm tra kết nối camera và thử lại.`;
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
        msg =
          `Không thể mở camera do bị chặn quyền${detail}. Nếu bạn đã bấm Cho phép trên Chrome, hãy tải lại trang (F5) để áp dụng quyền khung xem trước hoặc mở ứng dụng trong tab mới.`;
      } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        msg =
          `Không tìm thấy webcam trên thiết bị${detail}. Hãy gắn camera hoặc bấm nút Giả lập tay để kiểm thử.`;
      } else if (name === 'NotReadableError' || name === 'TrackStartError') {
        msg =
          `Camera đang bị ứng dụng khác (Zoom, Meet, Teams, OBS...) chiếm dụng${detail}. Hãy đóng ứng dụng đó rồi bấm Bật Camera lại.`;
      } else if (name === 'OverconstrainedError') {
        msg =
          `Camera không hỗ trợ cấu hình độ phân giải yêu cầu${detail}. Hãy chọn lại "Camera mặc định" rồi thử lại.`;
      }
      this.status.cameraActive = false;
      this.status.cameraError = msg;
      return { ok: false, error: msg };
    }

    try {
      const videoTrack = this.stream.getVideoTracks()[0];
      if (videoTrack) {
        videoTrack.onended = () => {
          this.stopCamera(videoEl);
          this.status.cameraError = 'Webcam đã bị ngắt kết nối.';
          this.onStreamEnded?.();
        };
      }

      videoEl.autoplay = true;
      videoEl.playsInline = true;
      videoEl.muted = true;
      videoEl.srcObject = this.stream;

      // Critical black-frame prevention: wait for metadata before play() & frame sends
      await waitForLoadedMetadata(videoEl);
      try {
        await videoEl.play();
      } catch (playErr) {
        // Retry once after brief tick in case autoplay was interrupted during stream attach
        if (playErr instanceof DOMException && playErr.name === 'AbortError') {
          await new Promise((r) => setTimeout(r, 80));
          await videoEl.play();
        } else {
          throw playErr;
        }
      }

      this.status.cameraActive = true;
      this.status.simulatedMode = false;
      this.lastVideoTime = -1;
      void this.ensureModelLoaded();
      return { ok: true };
    } catch (err) {
      this.stopCamera(videoEl);
      const name = err instanceof DOMException ? err.name : '';
      const detail = name ? ` (${name})` : '';
      const msg = `Đã kết nối webcam nhưng không phát được hình ảnh${detail}. Hãy bấm Bật Camera lại hoặc tải lại trang.`;
      this.status.cameraActive = false;
      this.status.cameraError = msg;
      return { ok: false, error: msg };
    }
  }

  public stopCamera(videoEl?: HTMLVideoElement | null): void {
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.onended = null;
        track.stop();
      }
      this.stream = null;
    }
    if (videoEl) {
      videoEl.onloadedmetadata = null;
      videoEl.pause();
      videoEl.srcObject = null;
    }
    this.status.cameraActive = false;
    this.status.fps = 0;
    this.fpsSamples = [];
    this.lastFrameTs = 0;
    this.lastVideoTime = -1;
  }

  public detectFrame(
    videoEl: HTMLVideoElement,
    nowMs: number
  ): { landmarks: HandLandmark[] | null; updated: boolean } {
    if (
      !this.status.cameraActive ||
      videoEl.readyState < 2 ||
      videoEl.videoWidth === 0 ||
      videoEl.videoHeight === 0
    ) {
      return { landmarks: null, updated: false };
    }

    if (this.lastFrameTs > 0) {
      const delta = nowMs - this.lastFrameTs;
      if (delta > 0 && delta < 1000) {
        this.fpsSamples.push(1000 / delta);
        if (this.fpsSamples.length > 10) this.fpsSamples.shift();
        const avg =
          this.fpsSamples.reduce((s, v) => s + v, 0) / this.fpsSamples.length;
        this.status.fps = Math.round(avg);
      }
    }
    this.lastFrameTs = nowMs;

    if (!this.landmarker || videoEl.currentTime === this.lastVideoTime) {
      return { landmarks: null, updated: false };
    }
    this.lastVideoTime = videoEl.currentTime;

    try {
      const res = this.landmarker.detectForVideo(videoEl, nowMs);
      const firstHand = res?.landmarks?.[0] ?? null;
      return { landmarks: firstHand, updated: true };
    } catch {
      return { landmarks: null, updated: false };
    }
  }

  public dispose(): void {
    this.stopCamera(null);
    if (this.landmarker?.close) {
      try {
        this.landmarker.close();
      } catch {
        // Ignore teardown errors
      }
    }
    this.landmarker = null;
    this.status.modelReady = false;
  }
}
