import test from 'node:test';
import assert from 'node:assert/strict';

import {
  classifyHandGesture,
  buildSimulatedHandLandmarks,
  computeCoverTransform,
  GestureDebouncer,
  HAND_GESTURE_META,
  HAND_DEBOUNCE_MS,
  HAND_LOST_STOP_MS,
  type HandGestureCommand,
  type HandLandmark,
} from './handGestureController';

function rotateLandmarks(lm: HandLandmark[], rad: number): HandLandmark[] {
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  return lm.map((p) => {
    const dx = p.x - 0.5;
    const dy = p.y - 0.5;
    return {
      x: 0.5 + dx * cos - dy * sin,
      y: 0.5 + dx * sin + dy * cos,
      z: p.z ?? 0,
    };
  });
}

test('classifyHandGesture recognizes all 6 static poses accurately', () => {
  const expected: HandGestureCommand[] = [
    'STOP',
    'FORWARD',
    'TURN_LEFT',
    'TURN_RIGHT',
    'BACKWARD',
    'SPIN',
  ];

  for (const gesture of expected) {
    const lm = buildSimulatedHandLandmarks(gesture, 0);
    const res = classifyHandGesture(lm, false);
    assert.equal(
      res.command,
      gesture,
      `Expected ${gesture}, got ${res.command} (fingers=${JSON.stringify(res.fingers)})`
    );
    assert.ok(
      res.confidence >= 0.9,
      `Expected high confidence for ${gesture}, got ${res.confidence}`
    );
  }
});

test('classifyHandGesture is rotation-invariant when hand is tilted', () => {
  const poses: HandGestureCommand[] = [
    'STOP',
    'FORWARD',
    'TURN_LEFT',
    'TURN_RIGHT',
    'BACKWARD',
    'SPIN',
  ];
  const angles = [-Math.PI / 2, -Math.PI / 4, Math.PI / 4, Math.PI / 2];

  for (const pose of poses) {
    const base = buildSimulatedHandLandmarks(pose, 0);
    for (const rad of angles) {
      const tilted = rotateLandmarks(base, rad);
      const res = classifyHandGesture(tilted, true);
      assert.equal(
        res.command,
        pose,
        `Tilt ${(rad * 180) / Math.PI}° broke ${pose} -> got ${res.command}`
      );
    }
  }
});

test('classifyHandGesture returns STOP for unmatched 4-finger pose or incomplete landmarks', () => {
  // Build 4 fingers extended (index, middle, ring, pinky), thumb folded
  const five = buildSimulatedHandLandmarks('BACKWARD', 0);
  const fist = buildSimulatedHandLandmarks('STOP', 0);
  const fourFingers = [...five];
  fourFingers[3] = { ...fist[3] };
  fourFingers[4] = { ...fist[4] };

  assert.equal(classifyHandGesture(fourFingers, false).command, 'STOP');
  assert.equal(classifyHandGesture(null).command, 'STOP');
  assert.equal(classifyHandGesture([]).command, 'STOP');
  assert.equal(classifyHandGesture([{ x: 0.5, y: 0.5 }]).command, 'STOP');
});

test('GestureDebouncer enforces ~150 ms stability before switching command', () => {
  assert.equal(HAND_DEBOUNCE_MS, 150);
  assert.equal(HAND_LOST_STOP_MS, 800);

  const debouncer = new GestureDebouncer(150);
  assert.equal(debouncer.getStable(), 'STOP');

  // Starts pending at t=1000
  assert.equal(debouncer.push('FORWARD', 1000), 'STOP');
  assert.equal(debouncer.push('FORWARD', 1080), 'STOP');
  assert.equal(debouncer.push('FORWARD', 1149), 'STOP');

  // Commits at t=1150 (150ms elapsed)
  assert.equal(debouncer.push('FORWARD', 1150), 'FORWARD');

  // Flicker resets timer without dropping active FORWARD command
  assert.equal(debouncer.push('TURN_LEFT', 1200), 'FORWARD');
  assert.equal(debouncer.push('TURN_LEFT', 1320), 'FORWARD');
  assert.equal(debouncer.push('STOP', 1340), 'FORWARD');
  assert.equal(debouncer.push('STOP', 1490), 'STOP');

  debouncer.force('SPIN', 2000);
  assert.equal(debouncer.getStable(), 'SPIN');
  debouncer.reset();
  assert.equal(debouncer.getStable(), 'STOP');
});

test('computeCoverTransform aligns 16:9 webcam inside 4:3 preview box pixel-accurately', () => {
  const same = computeCoverTransform(640, 480, 640, 480);
  assert.deepEqual(same, { drawW: 640, drawH: 480, offsetX: 0, offsetY: 0 });

  const wide = computeCoverTransform(1280, 720, 640, 480);
  assert.equal(wide.drawH, 480);
  assert.ok(Math.abs(wide.drawW - (480 * 16) / 9) < 0.01);
  assert.ok(wide.offsetX < 0);
  assert.equal(wide.offsetY, 0);
});

test('HAND_GESTURE_META matches exact v/omega specification for all 6 poses', () => {
  assert.equal(HAND_GESTURE_META.STOP.linearV, 0);
  assert.equal(HAND_GESTURE_META.STOP.angularOmega, 0);

  assert.equal(HAND_GESTURE_META.FORWARD.linearV, 0.16);
  assert.equal(HAND_GESTURE_META.FORWARD.angularOmega, 0);

  assert.equal(HAND_GESTURE_META.TURN_LEFT.linearV, 0.08);
  assert.equal(HAND_GESTURE_META.TURN_LEFT.angularOmega, 0.08);
  assert.ok(HAND_GESTURE_META.TURN_LEFT.leftWheelNorm < HAND_GESTURE_META.TURN_LEFT.rightWheelNorm);

  assert.equal(HAND_GESTURE_META.TURN_RIGHT.linearV, 0.08);
  assert.equal(HAND_GESTURE_META.TURN_RIGHT.angularOmega, -0.08);
  assert.ok(HAND_GESTURE_META.TURN_RIGHT.leftWheelNorm > HAND_GESTURE_META.TURN_RIGHT.rightWheelNorm);

  assert.equal(HAND_GESTURE_META.BACKWARD.linearV, -0.16);
  assert.equal(HAND_GESTURE_META.BACKWARD.angularOmega, 0);

  assert.equal(HAND_GESTURE_META.SPIN.linearV, 0);
  assert.equal(HAND_GESTURE_META.SPIN.angularOmega, 0.08);
  assert.ok(HAND_GESTURE_META.SPIN.leftWheelNorm < 0);
  assert.ok(HAND_GESTURE_META.SPIN.rightWheelNorm > 0);
});
