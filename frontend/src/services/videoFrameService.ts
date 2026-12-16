import {
  MAX_VIDEO_DURATION_SECONDS,
  MAX_VIDEO_FILE_BYTES,
  MAX_VIDEO_FRAME_DIMENSION,
  VIDEO_FRAME_INTERVAL_SECONDS,
} from "../constants/annotation";
import { planVideoSampling, type VideoSamplingPlan } from "../utils/videoSampling";

export type SampledVideoSegment = {
  frames: Blob[];
  width: number;
  height: number;
  interval: number;
  duration: number;
  sourceDuration: number;
};

export interface VideoFrameSampler {
  sample(file: File, startTime: number): Promise<SampledVideoSegment>;
}

class BrowserVideoFrameSampler implements VideoFrameSampler {
  async sample(file: File, startTime: number): Promise<SampledVideoSegment> {
    if (file.size > MAX_VIDEO_FILE_BYTES) {
      throw new Error("Video mode supports MP4 files up to 100 MiB.");
    }
    const url = URL.createObjectURL(file);
    const video = document.createElement("video");
    video.preload = "auto";
    video.muted = true;
    video.src = url;

    try {
      await this.waitForMetadata(video);
      const plan = planVideoSampling({
        sourceDuration: video.duration,
        sourceWidth: video.videoWidth,
        sourceHeight: video.videoHeight,
        startTime,
        maxDuration: MAX_VIDEO_DURATION_SECONDS,
        interval: VIDEO_FRAME_INTERVAL_SECONDS,
        maxDimension: MAX_VIDEO_FRAME_DIMENSION,
        maxPixels: 921600,
      });
      const context = this.createContext(plan.width, plan.height);
      await this.ensureData(video);

      const frames: Blob[] = [];
      for (const frameTime of plan.frameTimes) {
        await this.seekTo(video, frameTime);
        context.drawImage(video, 0, 0, plan.width, plan.height);
        frames.push(await this.encodeFrame(context.canvas));
      }

      return {
        frames,
        width: plan.width,
        height: plan.height,
        interval: plan.interval,
        duration: plan.duration,
        sourceDuration: plan.sourceDuration,
      };
    } finally {
      video.removeAttribute("src");
      video.load();
      URL.revokeObjectURL(url);
    }
  }

  private waitForMetadata(video: HTMLVideoElement): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error("Could not read the selected MP4 video."));
    });
  }

  private async ensureData(video: HTMLVideoElement): Promise<void> {
    if (video.readyState >= 2) return;
    await new Promise<void>((resolve, reject) => {
      video.onloadeddata = () => resolve();
      video.onerror = () => reject(new Error("Could not decode the selected video."));
    });
  }

  private createContext(width: number, height: number): CanvasRenderingContext2D {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not create a canvas to sample video frames.");
    return context;
  }

  private async seekTo(video: HTMLVideoElement, frameTime: number): Promise<void> {
    if (Math.abs(video.currentTime - frameTime) <= 0.001) return;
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
        reject(new Error("Could not decode a video frame."));
      };
      const timeout = window.setTimeout(() => {
        cleanup();
        reject(new Error("Timed out while decoding a video frame."));
      }, 10000);
      video.addEventListener("seeked", onSeeked, { once: true });
      video.addEventListener("error", onError, { once: true });
      video.currentTime = frameTime;
    });
  }

  private encodeFrame(canvas: HTMLCanvasElement): Promise<Blob> {
    return new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error("Could not encode a sampled frame."))),
        "image/jpeg",
        0.82,
      );
    });
  }
}

export const videoFrameSampler: VideoFrameSampler = new BrowserVideoFrameSampler();

export function extractVideoFrames(file: File, startTime: number): Promise<SampledVideoSegment> {
  return videoFrameSampler.sample(file, startTime);
}

// Re-export plan type for tests/consumers that need the pure planning logic.
export type { VideoSamplingPlan };
