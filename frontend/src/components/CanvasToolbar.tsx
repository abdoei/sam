import type { ChangeEvent, FormEvent } from "react";
import { TOOL_ICONS, TOOL_LABELS, TOOLS_BY_APPROACH } from "../constants/annotation";
import type {
  AnnotationApproach,
  CocoImage,
  MediaMode,
  OutlineRing,
  SavedAnnotation,
  SegmentResponse,
  Tool,
  VideoFramePrompts,
  Viewport,
} from "../types/annotation";

type Props = {
  activeTrackedObjectId: number;
  annotationApproach: AnnotationApproach;
  cocoImages: CocoImage[];
  currentVideoFrame: number;
  imageMasks: Record<number, SegmentResponse>;
  imagePrompts: Record<number, VideoFramePrompts>;
  isLoadingCocoImage: boolean;
  isPreparingVideo: boolean;
  isRunning: boolean;
  jumpImageId: string;
  layers: { outline: boolean };
  mask: SegmentResponse | null;
  mediaMode: MediaMode;
  onClearActiveCondition: () => void;
  onFitImage: () => void;
  onJumpImageIdChange: (value: string) => void;
  onJumpToImageId: (event: FormEvent) => void;
  onLoadCocoImage: (imageId: number) => void;
  onNavigateCocoSample: (offset: -1 | 1) => void;
  onSelectAnnotationApproach: (approach: AnnotationApproach) => void;
  onSelectImageMode: () => void;
  onSelectTool: (tool: Tool) => void;
  onSelectVideoMode: () => void;
  onToggleReferenceMask: () => void;
  onVideoChange: (event: ChangeEvent<HTMLInputElement>) => void;
  outline: OutlineRing | null;
  outlineParts: OutlineRing[];
  outlineResult: SavedAnnotation | null;
  selectedCocoImageId: number | null;
  selectedCocoImageIndex: number;
  showReferenceMask: boolean;
  tool: Tool;
  videoFile: File | null;
  videoMasks: Record<string, Array<string | null>>;
  videoPrompts: Record<number, Record<number, VideoFramePrompts>>;
  viewport: Viewport | null;
};

export function CanvasToolbar(props: Props) {
  const {
    activeTrackedObjectId,
    annotationApproach,
    cocoImages,
    currentVideoFrame,
    imageMasks,
    imagePrompts,
    isLoadingCocoImage,
    isPreparingVideo,
    isRunning,
    jumpImageId,
    layers,
    mask,
    mediaMode,
    onClearActiveCondition,
    onFitImage,
    onJumpImageIdChange,
    onJumpToImageId,
    onLoadCocoImage,
    onNavigateCocoSample,
    onSelectAnnotationApproach,
    onSelectImageMode,
    onSelectTool,
    onSelectVideoMode,
    onToggleReferenceMask,
    onVideoChange,
    outline,
    outlineParts,
    outlineResult,
    selectedCocoImageId,
    selectedCocoImageIndex,
    showReferenceMask,
    tool,
    videoFile,
    videoMasks,
    videoPrompts,
    viewport,
  } = props;

  return (
    <div className="canvas-toolbar">
      <section className="toolbar-section toolbar-mode-section">
        <span className="toolbar-section-label">Mode &amp; approach</span>
        <div className="toolbar-section-controls">
          <div className="mode-group" role="group" aria-label="Annotation mode">
            <button
              aria-pressed={mediaMode === "image"}
              className={`mode-button ${mediaMode === "image" ? "selected" : ""}`}
              onClick={onSelectImageMode}
              type="button"
            >
              Image
            </button>
            <button
              aria-pressed={mediaMode === "video"}
              className={`mode-button ${mediaMode === "video" ? "selected" : ""}`}
              onClick={onSelectVideoMode}
              type="button"
            >
              Video
            </button>
          </div>
          {mediaMode === "image" && (
            <div className="tool-group" role="group" aria-label="Annotation approach">
              {(["sam2", "outline"] as const).map((approach) => (
                <button
                  aria-pressed={annotationApproach === approach}
                  className={`mode-button ${annotationApproach === approach ? "selected" : ""}`}
                  key={approach}
                  onClick={() => onSelectAnnotationApproach(approach)}
                  type="button"
                >
                  {approach === "sam2" ? "SAM2 prompts" : "Manual outline"}
                </button>
              ))}
            </div>
          )}
        </div>
      </section>

      <section className="toolbar-section toolbar-tools-section">
        <span className="toolbar-section-label">Annotation tools</span>
        <div className="toolbar-section-controls">
          <div
            className="tool-group"
            role="group"
            aria-label={annotationApproach === "sam2" ? "Prompt tool" : "Outline tool"}
          >
            {TOOLS_BY_APPROACH[annotationApproach].map((nextTool) => (
              <button
                className={`tool-button ${tool === nextTool ? "selected" : ""}`}
                key={nextTool}
                onClick={() => onSelectTool(nextTool)}
                type="button"
                aria-pressed={tool === nextTool}
              >
                <span className={`tool-icon ${nextTool}`} aria-hidden="true">
                  {TOOL_ICONS[nextTool]}
                </span>
                {TOOL_LABELS[nextTool]}
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="toolbar-section toolbar-sample-section">
        <span className="toolbar-section-label">
          {mediaMode === "image" ? "Sample navigation" : "Video source"}
        </span>
        <div className="toolbar-section-controls toolbar-sample-fields">
          {mediaMode === "image" ? (
            <>
              <div className="coco-sample-navigation">
                <button
                  aria-label="Previous COCO sample"
                  className="coco-sample-nav-button"
                  disabled={selectedCocoImageIndex <= 0 || isLoadingCocoImage}
                  onClick={() => onNavigateCocoSample(-1)}
                  type="button"
                >
                  Previous
                </button>
                <label className="coco-sample-select">
                  <span>COCO sample</span>
                  <select
                    aria-label="Choose a COCO validation image"
                    disabled={!cocoImages.length || isLoadingCocoImage}
                    onChange={(event) => {
                      if (event.currentTarget.value) onLoadCocoImage(Number(event.currentTarget.value));
                    }}
                    value={selectedCocoImageId ?? ""}
                  >
                    <option value="">{cocoImages.length ? "Select image…" : "Dataset unavailable"}</option>
                    {cocoImages.map((image) => (
                      <option key={image.id} value={image.id}>
                        {image.id} · {image.file_name}
                      </option>
                    ))}
                  </select>
                </label>
                <button
                  aria-label="Next COCO sample"
                  className="coco-sample-nav-button"
                  disabled={
                    selectedCocoImageIndex < 0 ||
                    selectedCocoImageIndex >= cocoImages.length - 1 ||
                    isLoadingCocoImage
                  }
                  onClick={() => onNavigateCocoSample(1)}
                  type="button"
                >
                  Next
                </button>
              </div>
              <form className="coco-jump" onSubmit={onJumpToImageId}>
                <label className="coco-jump-label" htmlFor="coco-jump-id">
                  Jump to id
                </label>
                <div className="coco-jump-row">
                  <input
                    disabled={!cocoImages.length || isLoadingCocoImage}
                    id="coco-jump-id"
                    inputMode="numeric"
                    onChange={(event) => onJumpImageIdChange(event.currentTarget.value)}
                    placeholder="e.g. 33114"
                    type="text"
                    value={jumpImageId}
                  />
                  <button
                    className="coco-jump-button"
                    disabled={!cocoImages.length || isLoadingCocoImage || !jumpImageId.trim()}
                    type="submit"
                  >
                    Go
                  </button>
                </div>
              </form>
            </>
          ) : (
            <label className="video-upload-button">
              {isPreparingVideo ? "Preparing…" : videoFile?.name ?? "Choose MP4"}
              <input
                accept="video/mp4,.mp4"
                disabled={isPreparingVideo || isRunning}
                onChange={onVideoChange}
                type="file"
              />
            </label>
          )}
        </div>
      </section>

      <section className="toolbar-section toolbar-actions-section">
        <span className="toolbar-section-label">Canvas actions</span>
        <div className="toolbar-section-controls">
          {mediaMode === "image" && viewport && (
            <button className="small-action-button" onClick={onFitImage} type="button">
              Fit image
            </button>
          )}
          {mediaMode === "image" && selectedCocoImageId !== null && (
            <button
              aria-pressed={showReferenceMask}
              className={`small-action-button ${showReferenceMask ? "selected" : ""}`}
              onClick={onToggleReferenceMask}
              title="Show the COCO ground-truth mask for this object"
              type="button"
            >
              {showReferenceMask ? "Hide reference mask" : "Show reference mask"}
            </button>
          )}
          <button
            className="text-button"
            onClick={onClearActiveCondition}
            type="button"
            title={layers.outline ? "Discard the outline drawn for this object" : "Discard the prompts and mask for this object"}
            disabled={
              layers.outline
                ? !outline && outlineParts.length === 0 && !outlineResult
                : mediaMode === "video"
                  ? !videoPrompts[activeTrackedObjectId]?.[currentVideoFrame] && !Object.keys(videoMasks).length
                  : !imagePrompts[activeTrackedObjectId] && !imageMasks[activeTrackedObjectId] && !mask
            }
          >
            {layers.outline ? "Clear outline" : "Clear prompts"}
          </button>
        </div>
      </section>
    </div>
  );
}
