import { useEffect, useState } from "react";
import type { ChangeEvent, RefObject } from "react";
import { VIDEO_FRAME_INTERVAL_SECONDS } from "../constants/annotation";
import { annotationApi } from "../services/annotationApi";
import { extractVideoFrames } from "../services/videoFrameService";
import { downloadDataUrl } from "../utils/download";
import { monotonicNow } from "../utils/time";
import { boxToPayload } from "../types/api";
import type { ImageSize, TrackedObject, VideoFramePrompts } from "../types/annotation";
import type { AnnotationTimer } from "./useAnnotationTimer";

type Params = {
  trackedObjects: TrackedObject[];
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  timer: AnnotationTimer;
  onError: (message: string | null) => void;
  onSetImageSize: (size: ImageSize | null) => void;
  onBeforeVideoLoad: () => void;
  onResetTiming: () => void;
  onSetInferenceMs: (ms: number | null) => void;
  onSetAnnotationSeconds: (seconds: number | null) => void;
  onSetIsRunning: (running: boolean) => void;
};

export function useVideoWorkspace({
  trackedObjects,
  videoRef,
  canvasRef,
  timer,
  onError,
  onSetImageSize,
  onBeforeVideoLoad,
  onResetTiming,
  onSetInferenceMs,
  onSetAnnotationSeconds,
  onSetIsRunning,
}: Params) {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoFrames, setVideoFrames] = useState<Blob[]>([]);
  const [videoDuration, setVideoDuration] = useState<number | null>(null);
  const [videoSegmentStart, setVideoSegmentStart] = useState(0);
  const [selectedVideoSegmentStart, setSelectedVideoSegmentStart] = useState(0);
  const [videoSegmentDuration, setVideoSegmentDuration] = useState(0);
  const [videoFrameInterval, setVideoFrameInterval] = useState(VIDEO_FRAME_INTERVAL_SECONDS);
  const [currentVideoFrame, setCurrentVideoFrame] = useState(0);
  const [videoPrompts, setVideoPrompts] = useState<Record<number, Record<number, VideoFramePrompts>>>({});
  const [videoMasks, setVideoMasks] = useState<Record<string, Array<string | null>>>({});
  const [isPreparingVideo, setIsPreparingVideo] = useState(false);
  const [isVideoPlaying, setIsVideoPlaying] = useState(false);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  async function handleVideoChange(event: ChangeEvent<HTMLInputElement>) {
    const nextFile = event.currentTarget.files?.[0] ?? null;
    if (!nextFile) return;
    if (nextFile.type !== "video/mp4" && !nextFile.name.toLowerCase().endsWith(".mp4")) {
      onError("Video mode currently supports MP4 files.");
      return;
    }
    videoRef.current?.pause();
    setIsVideoPlaying(false);
    onBeforeVideoLoad();
    setVideoFile(nextFile);
    setVideoFrames([]);
    setVideoDuration(null);
    setVideoSegmentStart(0);
    setSelectedVideoSegmentStart(0);
    setVideoSegmentDuration(0);
    setVideoMasks({});
    setVideoPrompts({});
    setCurrentVideoFrame(0);
    onSetImageSize(null);
    onError(null);
    onResetTiming();

    const nextUrl = URL.createObjectURL(nextFile);
    setVideoUrl(nextUrl);
    setIsPreparingVideo(true);
    try {
      const sampled = await extractVideoFrames(nextFile, 0);
      setVideoFrames(sampled.frames);
      onSetImageSize({ width: sampled.width, height: sampled.height });
      setVideoFrameInterval(sampled.interval);
      setVideoDuration(sampled.sourceDuration);
      setVideoSegmentStart(0);
      setSelectedVideoSegmentStart(0);
      setVideoSegmentDuration(sampled.duration);
      if (canvasRef.current) {
        canvasRef.current.width = sampled.width;
        canvasRef.current.height = sampled.height;
      }
    } catch (reason: unknown) {
      setVideoFrames([]);
      onError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsPreparingVideo(false);
    }
  }

  async function sampleVideoSegment(fileToSample: File, startTime: number) {
    videoRef.current?.pause();
    setIsVideoPlaying(false);
    setIsPreparingVideo(true);
    onError(null);
    try {
      const sampled = await extractVideoFrames(fileToSample, startTime);
      setVideoFrames(sampled.frames);
      onSetImageSize({ width: sampled.width, height: sampled.height });
      setVideoFrameInterval(sampled.interval);
      setVideoSegmentStart(startTime);
      setSelectedVideoSegmentStart(startTime);
      setVideoSegmentDuration(sampled.duration);
      setVideoMasks({});
      setVideoPrompts({});
      setCurrentVideoFrame(0);
      onResetTiming();
      if (canvasRef.current) {
        canvasRef.current.width = sampled.width;
        canvasRef.current.height = sampled.height;
      }
      if (videoRef.current) videoRef.current.currentTime = startTime;
    } catch (reason: unknown) {
      onError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsPreparingVideo(false);
    }
  }

  async function runVideoTracking() {
    const keyframes = Object.entries(videoPrompts).flatMap(([objectId, objectPrompts]) =>
      Object.entries(objectPrompts).map(([frameIndex, prompt]) => ({
        frame_index: Number(frameIndex),
        object_id: Number(objectId),
        prompt: { points: prompt.points, box: boxToPayload(prompt.box) },
      })),
    ).filter(({ prompt }) => prompt.points.length > 0 || prompt.box !== null);
    if (!videoFrames.length || !keyframes.length) return;
    const promptedObjectIds = new Set(keyframes.map(({ object_id }) => object_id));

    onSetIsRunning(true);
    onError(null);
    const started = monotonicNow();
    const form = new FormData();
    videoFrames.forEach((frame, frameIndex) => {
      form.append("frames", frame, `frame-${frameIndex.toString().padStart(5, "0")}.jpg`);
    });
    form.append("keyframes", JSON.stringify(keyframes));
    try {
      const body = await annotationApi.trackVideo(form, videoFrames.length, promptedObjectIds.size);
      setVideoMasks(body.mask_png_base64);
      onSetInferenceMs(monotonicNow() - started);
      const elapsedSeconds = timer.elapsedSeconds();
      if (elapsedSeconds !== null) {
        onSetAnnotationSeconds(elapsedSeconds);
        timer.reset();
      }
    } catch (reason: unknown) {
      onError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      onSetIsRunning(false);
    }
  }

  function downloadVideoMasks() {
    Object.entries(videoMasks).forEach(([objectId, objectMasks]) => {
      const objectName = trackedObjects.find((object) => object.id === Number(objectId))?.name ?? `Object-${objectId}`;
      objectMasks.forEach((encodedMask, frameIndex) => {
        if (!encodedMask) return;
        downloadDataUrl(
          `data:image/png;base64,${encodedMask}`,
          `${videoFile?.name.replace(/\.mp4$/i, "") ?? "video"}-${objectName.replace(/\s+/g, "-").toLowerCase()}-mask-${frameIndex.toString().padStart(5, "0")}.png`,
        );
      });
    });
  }

  return {
    videoFile, videoUrl, videoFrames, videoDuration, videoSegmentStart, selectedVideoSegmentStart,
    videoSegmentDuration, videoFrameInterval, currentVideoFrame, videoPrompts, videoMasks,
    isPreparingVideo, isVideoPlaying,
    setVideoPrompts, setVideoMasks, setCurrentVideoFrame, setSelectedVideoSegmentStart, setIsVideoPlaying,
    handleVideoChange, sampleVideoSegment, runVideoTracking, downloadVideoMasks,
  };
}
