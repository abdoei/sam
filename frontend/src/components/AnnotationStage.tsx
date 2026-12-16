import type { ChangeEvent, PointerEvent, RefObject } from "react";
import { MAX_VIDEO_DURATION_SECONDS } from "../constants/annotation";
import type { ImageSize, MediaMode, Tool, Viewport } from "../types/annotation";

type Props = {
  canvasRef: RefObject<HTMLCanvasElement | null>;
  currentVideoFrame: number;
  file: File | null;
  imageSize: ImageSize | null;
  imageUrl: string | null;
  isPreparingVideo: boolean;
  isRunning: boolean;
  isVideoPlaying: boolean;
  mediaMode: MediaMode;
  onCanvasPointerDown: (event: PointerEvent<HTMLCanvasElement>) => void;
  onCanvasPointerMove: (event: PointerEvent<HTMLCanvasElement>) => void;
  onCanvasPointerUp: (event: PointerEvent<HTMLCanvasElement>) => void;
  onFileChange: (event: ChangeEvent<HTMLInputElement>) => void;
  onImageLoad: (size: ImageSize) => void;
  imageRef: RefObject<HTMLImageElement | null>;
  onSampleVideoSegment: (startTime: number) => void;
  onSeekFrame: (frameIndex: number) => void;
  onSelectVideoSegmentStart: (startTime: number) => void;
  onToggleVideoPlayback: () => void;
  onVideoChange: (event: ChangeEvent<HTMLInputElement>) => void;
  onVideoEnded: () => void;
  onVideoTimeUpdate: (time: number, paused: boolean) => void;
  selectedVideoSegmentStart: number;
  tool: Tool;
  videoDuration: number | null;
  videoFile: File | null;
  videoFrameInterval: number;
  videoFrames: Blob[];
  videoRef: RefObject<HTMLVideoElement | null>;
  videoSegmentDuration: number;
  videoSegmentStart: number;
  videoUrl: string | null;
  viewport: Viewport | null;
};

export function AnnotationStage(props: Props) {
  const p = props;
  return (
    <>
      <div className={`image-stage ${p.mediaMode === "video" ? "video-stage" : ""} ${(p.mediaMode === "image" ? p.imageUrl : p.videoUrl) ? "has-image" : ""}`}>
        {p.mediaMode === "image" && p.imageUrl ? (
          <div
            className={`media-layer ${p.viewport ? "is-zoomed" : ""}`}
            style={p.viewport ? { aspectRatio: `${p.viewport.width} / ${p.viewport.height}`, width: "100%" } : undefined}
          >
            <img
              alt="Selected image for segmentation"
              className="source-image"
              onLoad={(event) => {
                const target = event.currentTarget;
                p.onImageLoad({ width: target.naturalWidth, height: target.naturalHeight });
              }}
              ref={p.imageRef}
              src={p.imageUrl}
              style={
                p.viewport && p.imageSize
                  ? {
                      position: "absolute",
                      left: `${(-p.viewport.x / p.viewport.width) * 100}%`,
                      top: `${(-p.viewport.y / p.viewport.height) * 100}%`,
                      width: `${(p.imageSize.width / p.viewport.width) * 100}%`,
                      height: `${(p.imageSize.height / p.viewport.height) * 100}%`,
                      maxWidth: "none",
                      maxHeight: "none",
                    }
                  : undefined
              }
            />
            <canvas
              aria-label="Click to add prompts or drag to draw a box"
              className={`prompt-canvas cursor-${p.tool}`}
              onPointerDown={p.onCanvasPointerDown}
              onPointerMove={p.onCanvasPointerMove}
              onPointerUp={p.onCanvasPointerUp}
              ref={p.canvasRef}
            />
          </div>
        ) : p.mediaMode === "image" ? (
          <label className="upload-prompt">
            <input accept="image/png,image/jpeg,image/webp" onChange={p.onFileChange} type="file" />
            <span className="upload-icon" aria-hidden="true">↑</span>
            <strong>Choose an image to begin</strong>
            <span>PNG, JPG, or WebP · up to 15 MiB</span>
            <span className="upload-button">Browse files</span>
          </label>
        ) : p.videoUrl ? (
          <div className="media-layer">
            <video
              className="source-image source-video"
              onEnded={p.onVideoEnded}
              onTimeUpdate={(event) => p.onVideoTimeUpdate(event.currentTarget.currentTime, event.currentTarget.paused)}
              ref={p.videoRef}
              src={p.videoUrl}
            />
            <canvas
              aria-label="Click to add video tracking prompts"
              className={`prompt-canvas cursor-${p.tool}`}
              onPointerDown={p.onCanvasPointerDown}
              onPointerMove={p.onCanvasPointerMove}
              onPointerUp={p.onCanvasPointerUp}
              ref={p.canvasRef}
            />
          </div>
        ) : (
          <label className="upload-prompt">
            <input accept="video/mp4,.mp4" onChange={p.onVideoChange} type="file" />
            <span className="upload-icon" aria-hidden="true">▶</span>
            <strong>Choose a video to track</strong>
            <span>MP4 · track up to 15 seconds from any point · sampled at 2 frames/second</span>
            <span className="upload-button">Browse videos</span>
          </label>
        )}
      </div>

      {p.mediaMode === "video" && p.videoUrl && (
        <div className="video-segment-control">
          <label>
            Tracking segment starts at <strong>{p.selectedVideoSegmentStart.toFixed(1)}s</strong>
            {p.videoDuration !== null && (
              <input
                aria-label="Choose tracking segment start"
                disabled={p.isPreparingVideo || p.isRunning || p.videoDuration <= MAX_VIDEO_DURATION_SECONDS}
                max={Math.max(0, Math.floor((p.videoDuration - MAX_VIDEO_DURATION_SECONDS) * 2) / 2)}
                min={0}
                onChange={(event) => p.onSelectVideoSegmentStart(Number(event.currentTarget.value))}
                step={0.5}
                type="range"
                value={p.selectedVideoSegmentStart}
              />
            )}
          </label>
          <span>
            Active segment starts at {p.videoSegmentStart.toFixed(1)}s · Tracking {Math.min(MAX_VIDEO_DURATION_SECONDS, p.videoDuration ?? 0).toFixed(1)}s of {(p.videoDuration ?? 0).toFixed(1)}s
          </span>
          {p.videoFile && p.videoDuration !== null && p.videoDuration > MAX_VIDEO_DURATION_SECONDS && (
            <button
              className="secondary-button"
              disabled={p.isPreparingVideo || p.isRunning || p.selectedVideoSegmentStart === p.videoSegmentStart}
              onClick={() => p.onSampleVideoSegment(p.selectedVideoSegmentStart)}
              type="button"
            >
              {p.isPreparingVideo ? "Sampling…" : "Apply tracking segment"}
            </button>
          )}
        </div>
      )}

      {p.mediaMode === "video" && p.videoUrl && (
        <div className="video-controls">
          <button className="secondary-button" onClick={p.onToggleVideoPlayback} type="button">
            {p.isVideoPlaying ? "Pause" : "Play"}
          </button>
          <input
            aria-label="Seek video frame"
            disabled={!p.videoFrames.length}
            max={Math.max(0, p.videoFrames.length - 1)}
            min={0}
            onChange={(event) => p.onSeekFrame(Number(event.currentTarget.value))}
            step={1}
            type="range"
            value={p.currentVideoFrame}
          />
          <span>
            Frame {p.videoFrames.length ? p.currentVideoFrame + 1 : 0} / {p.videoFrames.length}
          </span>
        </div>
      )}

      {p.mediaMode === "image" && p.imageUrl && (
        <div className="image-footer">
          <div>
            <strong>{p.file?.name}</strong>
            {p.imageSize && <span>{p.imageSize.width} × {p.imageSize.height}px</span>}
          </div>
          <label className="change-image">
            Change image
            <input accept="image/png,image/jpeg,image/webp" onChange={p.onFileChange} type="file" />
          </label>
        </div>
      )}
      {p.mediaMode === "video" && p.videoUrl && (
        <div className="image-footer">
          <div>
            <strong>{p.videoFile?.name}</strong>
            <span>{p.videoFrames.length} tracking frames · frame {p.currentVideoFrame + 1}</span>
          </div>
          <span className="video-footnote">Add prompts for each object, then track them through the clip.</span>
        </div>
      )}
    </>
  );
}
