import { MAX_VIDEO_DURATION_SECONDS } from "../constants/annotation";
import { useStageContext } from "../context/AnnotateContext";

export function AnnotationStage() {
  const { state, actions } = useStageContext();
  const {
    canvasRef,
    currentVideoFrame,
    file,
    imageRef,
    imageSize,
    imageUrl,
    isPreparingVideo,
    isRunning,
    isVideoPlaying,
    mediaMode,
    selectedVideoSegmentStart,
    tool,
    videoDuration,
    videoFile,
    videoFrames,
    videoRef,
    videoSegmentStart,
    videoUrl,
    viewport,
  } = state;
  const {
    onCanvasPointerDown,
    onCanvasPointerMove,
    onCanvasPointerUp,
    onFileChange,
    onImageLoad,
    onSampleVideoSegment,
    onSeekFrame,
    onSelectVideoSegmentStart,
    onToggleVideoPlayback,
    onVideoChange,
    onVideoEnded,
    onVideoTimeUpdate,
  } = actions;

  return (
    <>
      <div className={`image-stage ${mediaMode === "video" ? "video-stage" : ""} ${(mediaMode === "image" ? imageUrl : videoUrl) ? "has-image" : ""}`}>
        {mediaMode === "image" && imageUrl ? (
          <div
            className={`media-layer ${viewport ? "is-zoomed" : ""}`}
            style={viewport ? { aspectRatio: `${viewport.width} / ${viewport.height}`, width: "100%" } : undefined}
          >
            <img
              alt="Selected image for segmentation"
              className="source-image"
              onLoad={(event) => {
                const target = event.currentTarget;
                onImageLoad({ width: target.naturalWidth, height: target.naturalHeight });
              }}
              ref={imageRef}
              src={imageUrl}
              style={
                viewport && imageSize
                  ? {
                      position: "absolute",
                      left: `${(-viewport.x / viewport.width) * 100}%`,
                      top: `${(-viewport.y / viewport.height) * 100}%`,
                      width: `${(imageSize.width / viewport.width) * 100}%`,
                      height: `${(imageSize.height / viewport.height) * 100}%`,
                      maxWidth: "none",
                      maxHeight: "none",
                    }
                  : undefined
              }
            />
            <canvas
              aria-label="Click to add prompts or drag to draw a box"
              className={`prompt-canvas cursor-${tool}`}
              onPointerDown={onCanvasPointerDown}
              onPointerMove={onCanvasPointerMove}
              onPointerUp={onCanvasPointerUp}
              ref={canvasRef}
            />
          </div>
        ) : mediaMode === "image" ? (
          <label className="upload-prompt">
            <input accept="image/png,image/jpeg,image/webp" onChange={onFileChange} type="file" />
            <span className="upload-icon" aria-hidden="true">↑</span>
            <strong>Choose an image to begin</strong>
            <span>PNG, JPG, or WebP · up to 15 MiB</span>
            <span className="upload-button">Browse files</span>
          </label>
        ) : videoUrl ? (
          <div className="media-layer">
            <video
              className="source-image source-video"
              onEnded={onVideoEnded}
              onTimeUpdate={(event) => onVideoTimeUpdate(event.currentTarget.currentTime, event.currentTarget.paused)}
              ref={videoRef}
              src={videoUrl}
            />
            <canvas
              aria-label="Click to add video tracking prompts"
              className={`prompt-canvas cursor-${tool}`}
              onPointerDown={onCanvasPointerDown}
              onPointerMove={onCanvasPointerMove}
              onPointerUp={onCanvasPointerUp}
              ref={canvasRef}
            />
          </div>
        ) : (
          <label className="upload-prompt">
            <input accept="video/mp4,.mp4" onChange={onVideoChange} type="file" />
            <span className="upload-icon" aria-hidden="true">▶</span>
            <strong>Choose a video to track</strong>
            <span>MP4 · track up to 15 seconds from any point · sampled at 2 frames/second</span>
            <span className="upload-button">Browse videos</span>
          </label>
        )}
      </div>

      {mediaMode === "video" && videoUrl && (
        <div className="video-segment-control">
          <label>
            Tracking segment starts at <strong>{selectedVideoSegmentStart.toFixed(1)}s</strong>
            {videoDuration !== null && (
              <input
                aria-label="Choose tracking segment start"
                disabled={isPreparingVideo || isRunning || videoDuration <= MAX_VIDEO_DURATION_SECONDS}
                max={Math.max(0, Math.floor((videoDuration - MAX_VIDEO_DURATION_SECONDS) * 2) / 2)}
                min={0}
                onChange={(event) => onSelectVideoSegmentStart(Number(event.currentTarget.value))}
                step={0.5}
                type="range"
                value={selectedVideoSegmentStart}
              />
            )}
          </label>
          <span>
            Active segment starts at {videoSegmentStart.toFixed(1)}s · Tracking {Math.min(MAX_VIDEO_DURATION_SECONDS, videoDuration ?? 0).toFixed(1)}s of {(videoDuration ?? 0).toFixed(1)}s
          </span>
          {videoFile && videoDuration !== null && videoDuration > MAX_VIDEO_DURATION_SECONDS && (
            <button
              className="secondary-button"
              disabled={isPreparingVideo || isRunning || selectedVideoSegmentStart === videoSegmentStart}
              onClick={() => onSampleVideoSegment(selectedVideoSegmentStart)}
              type="button"
            >
              {isPreparingVideo ? "Sampling…" : "Apply tracking segment"}
            </button>
          )}
        </div>
      )}

      {mediaMode === "video" && videoUrl && (
        <div className="video-controls">
          <button className="secondary-button" onClick={onToggleVideoPlayback} type="button">
            {isVideoPlaying ? "Pause" : "Play"}
          </button>
          <input
            aria-label="Seek video frame"
            disabled={!videoFrames.length}
            max={Math.max(0, videoFrames.length - 1)}
            min={0}
            onChange={(event) => onSeekFrame(Number(event.currentTarget.value))}
            step={1}
            type="range"
            value={currentVideoFrame}
          />
          <span>
            Frame {videoFrames.length ? currentVideoFrame + 1 : 0} / {videoFrames.length}
          </span>
        </div>
      )}

      {mediaMode === "image" && imageUrl && (
        <div className="image-footer">
          <div>
            <strong>{file?.name}</strong>
            {imageSize && <span>{imageSize.width} × {imageSize.height}px</span>}
          </div>
          <label className="change-image">
            Change image
            <input accept="image/png,image/jpeg,image/webp" onChange={onFileChange} type="file" />
          </label>
        </div>
      )}
      {mediaMode === "video" && videoUrl && (
        <div className="image-footer">
          <div>
            <strong>{videoFile?.name}</strong>
            <span>{videoFrames.length} tracking frames · frame {currentVideoFrame + 1}</span>
          </div>
          <span className="video-footnote">Add prompts for each object, then track them through the cli</span>
        </div>
      )}
    </>
  );
}
