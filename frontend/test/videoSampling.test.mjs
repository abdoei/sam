import assert from "node:assert/strict";
import test from "node:test";

import { planVideoSampling } from "../src/utils/videoSampling.ts";

test("plans frame times and scaled dimensions for a short segment", () => {
  const plan = planVideoSampling({
    sourceDuration: 10,
    sourceWidth: 1920,
    sourceHeight: 1080,
    startTime: 2,
    maxDuration: 15,
    interval: 0.5,
    maxDimension: 1280,
    maxPixels: 921600,
  });

  assert.equal(plan.width, 1280);
  assert.equal(plan.height, 720);
  assert.equal(plan.duration, 8);
  assert.equal(plan.frameCount, 16);
  assert.equal(plan.frameTimes[0], 2);
  assert.equal(plan.frameTimes.at(-1), 9.5);
});

test("caps duration to remaining video and clamps last frame before end", () => {
  const plan = planVideoSampling({
    sourceDuration: 5,
    sourceWidth: 640,
    sourceHeight: 480,
    startTime: 4.8,
    maxDuration: 15,
    interval: 0.5,
    maxDimension: 1280,
    maxPixels: 921600,
  });

  assert.ok(Math.abs(plan.duration - 0.2) < 1e-9);
  assert.equal(plan.frameCount, 1);
  assert.equal(plan.frameTimes[0], 4.8);
});

test("rejects videos without a readable duration", () => {
  assert.throws(
    () =>
      planVideoSampling({
        sourceDuration: Number.NaN,
        sourceWidth: 100,
        sourceHeight: 100,
        startTime: 0,
        maxDuration: 15,
        interval: 0.5,
        maxDimension: 1280,
        maxPixels: 921600,
      }),
    /no readable duration/,
  );
});
