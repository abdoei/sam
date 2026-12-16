import type { RefObject } from "react";

type Params = {
  videoRef: RefObject<HTMLVideoElement | null>;
  videoSegmentStart: number;
  videoSegmentDuration: number;
  videoFrameInterval: number;
  videoFrames: unknown[];
  setCurrentVideoFrame: (frame: number) => void;
  setIsVideoPlaying: (playing: boolean) => void;
  onError: (message: string | null) => void;
};

export function useVideoPlayback({
  videoRef,
  videoSegmentStart,
  videoSegmentDuration,
  videoFrameInterval,
  videoFrames,
  setCurrentVideoFrame,
  setIsVideoPlaying,
  onError,
}: Params) {
  function seekFrame(frameIndex: number) {
    setCurrentVideoFrame(frameIndex);
    if (videoRef.current) {
      videoRef.current.currentTime = videoSegmentStart + frameIndex * videoFrameInterval;
    }
  }

  function selectSegmentStart(startTime: number) {
    videoRef.current?.pause();
    setIsVideoPlaying(false);
    if (videoRef.current) videoRef.current.currentTime = startTime;
  }

  function togglePlayback() {
    const player = videoRef.current;
    if (!player) return;
    if (player.paused) {
      player.play().then(() => setIsVideoPlaying(true)).catch((reason: unknown) => {
        onError(reason instanceof Error ? reason.message : String(reason));
      });
    } else {
      player.pause();
      setIsVideoPlaying(false);
    }
  }

  function handleTimeUpdate(time: number, paused: boolean) {
    const segmentEnd = videoSegmentStart + videoSegmentDuration;
    if (time >= segmentEnd && !paused) {
      if (videoRef.current) {
        videoRef.current.pause();
        videoRef.current.currentTime = Math.max(videoSegmentStart, segmentEnd - 0.01);
      }
      setIsVideoPlaying(false);
    }
    const frameIndex = Math.min(
      videoFrames.length - 1,
      Math.round(Math.max(0, time - videoSegmentStart) / videoFrameInterval),
    );
    if (frameIndex >= 0) setCurrentVideoFrame(frameIndex);
  }

  return { seekFrame, selectSegmentStart, togglePlayback, handleTimeUpdate };
}
