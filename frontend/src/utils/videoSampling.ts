export type VideoSamplingPlan = {
  width: number;
  height: number;
  duration: number;
  frameCount: number;
  frameTimes: number[];
  interval: number;
  sourceDuration: number;
};

export type VideoSamplingInput = {
  sourceDuration: number;
  sourceWidth: number;
  sourceHeight: number;
  startTime: number;
  maxDuration: number;
  interval: number;
  maxDimension: number;
  maxPixels: number;
};

/**
 * Pure sampling-plan calculation (no DOM). Keeps video sampling testable and
 * makes the browser sampler depend on a small, deterministic computation.
 */
export function planVideoSampling(input: VideoSamplingInput): VideoSamplingPlan {
  const {
    sourceDuration,
    sourceWidth,
    sourceHeight,
    startTime,
    maxDuration,
    interval,
    maxDimension,
    maxPixels,
  } = input;

  if (!Number.isFinite(sourceDuration) || sourceDuration <= 0) {
    throw new Error("The selected video has no readable duration.");
  }

  const scale = Math.min(
    1,
    maxDimension / sourceWidth,
    maxDimension / sourceHeight,
    Math.sqrt(maxPixels / (sourceWidth * sourceHeight)),
  );
  const width = Math.max(1, Math.round(sourceWidth * scale));
  const height = Math.max(1, Math.round(sourceHeight * scale));
  const duration = Math.min(maxDuration, sourceDuration - startTime);
  const frameCount = Math.ceil(duration / interval);
  const frameTimes = Array.from({ length: frameCount }, (_, frameIndex) =>
    Math.min(startTime + frameIndex * interval, Math.max(0, sourceDuration - 0.01)),
  );

  return { width, height, duration, frameCount, frameTimes, interval, sourceDuration };
}
