import {
  MAX_VIDEO_DURATION_SECONDS,
  MAX_VIDEO_FILE_BYTES,
  MAX_VIDEO_FRAME_DIMENSION,
  VIDEO_FRAME_INTERVAL_SECONDS,
} from "../constants/annotation";

export type SampledVideoSegment = {
  frames: Blob[];
  width: number;
  height: number;
  interval: number;
  duration: number;
  sourceDuration: number;
};

export async function extractVideoFrames(
  file: File,
  startTime: number,
): Promise<SampledVideoSegment> {
  if (file.size > MAX_VIDEO_FILE_BYTES) {
    throw new Error("Video mode supports MP4 files up to 100 MiB.");
  }
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.preload = "auto";
  video.muted = true;
  video.src = url;

  try {
    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error("Could not read the selected MP4 video."));
    });
    if (!Number.isFinite(video.duration) || video.duration <= 0) {
      throw new Error("The selected video has no readable duration.");
    }

    const scale = Math.min(
      1,
      MAX_VIDEO_FRAME_DIMENSION / video.videoWidth,
      MAX_VIDEO_FRAME_DIMENSION / video.videoHeight,
      Math.sqrt(921600 / (video.videoWidth * video.videoHeight)),
    );
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not create a canvas to sample video frames.");

    if (video.readyState < 2) {
      await new Promise<void>((resolve, reject) => {
        video.onloadeddata = () => resolve();
        video.onerror = () => reject(new Error("Could not decode the selected video."));
      });
    }

    const duration = Math.min(MAX_VIDEO_DURATION_SECONDS, video.duration - startTime);
    const frameCount = Math.ceil(duration / VIDEO_FRAME_INTERVAL_SECONDS);
    const frames: Blob[] = [];
    for (let frameIndex = 0; frameIndex < frameCount; frameIndex += 1) {
      const frameTime = Math.min(
        startTime + frameIndex * VIDEO_FRAME_INTERVAL_SECONDS,
        Math.max(0, video.duration - 0.01),
      );
      if (Math.abs(video.currentTime - frameTime) > 0.001) {
        await new Promise<void>((resolve, reject) => {
          const cleanup = () => {
            clearTimeout(timeout);
            video.removeEventListener("seeked", onSeeked);
            video.removeEventListener("error", onError);
          };
          const onSeeked = () => {
            cleanup();
            resolve();
          };
          const onError = () => {
            cleanup();
            reject(new Error(`Could not decode video frame ${frameIndex}.`));
          };
          const timeout = window.setTimeout(() => {
            cleanup();
            reject(new Error(`Timed out while decoding video frame ${frameIndex}.`));
          }, 10000);
          video.addEventListener("seeked", onSeeked, { once: true });
          video.addEventListener("error", onError, { once: true });
          video.currentTime = frameTime;
        });
      }
      context.drawImage(video, 0, 0, width, height);
      const frame = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob(
          (blob) => (blob ? resolve(blob) : reject(new Error("Could not encode a sampled frame."))),
          "image/jpeg",
          0.82,
        );
      });
      frames.push(frame);
    }

    return {
      frames,
      width,
      height,
      interval: VIDEO_FRAME_INTERVAL_SECONDS,
      duration,
      sourceDuration: video.duration,
    };
  } finally {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}
