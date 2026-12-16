import { OUTLINE_TOOLS } from "../constants/annotation";
import type {
  AnnotationApproach,
  HealthResponse,
  MediaMode,
  OutlineRing,
  SavedAnnotation,
  SegmentResponse,
  Tool,
  TrackedObject,
  VideoFramePrompts,
} from "../types/annotation";

type Props = {
  activeObjectPrompts: VideoFramePrompts;
  activeTarget?: TrackedObject;
  activeTrackedObjectId: number;
  annotationApproach: AnnotationApproach;
  annotationId: string;
  annotationProgress: { total: number; samDone: number; outlineDone: number } | null;
  annotationSeconds: number | null;
  canRun: boolean;
  currentVideoFrame: number;
  datasetError: string | null;
  error: string | null;
  health: HealthResponse | null;
  healthError: string | null;
  highlightedPoint: number | null;
  imageMasks: Record<number, SegmentResponse>;
  imagePrompts: Record<number, VideoFramePrompts>;
  inferenceMs: number | null;
  inferenceRuns: number;
  isLoadingCocoImage: boolean;
  isPreparingVideo: boolean;
  isRunning: boolean;
  isSavingAnnotation: boolean;
  isSavingOutline: boolean;
  layers: { outline: boolean; promptChips: boolean };
  mask: SegmentResponse | null;
  mediaMode: MediaMode;
  onAcceptAnnotation: () => void;
  onAddTrackedObject: () => void;
  onAnnotationIdChange: (value: string) => void;
  onClearObjectWork: (objectId: number) => void;
  onClearOutline: () => void;
  onClosePolygon: () => void;
  onDownloadVideoMasks: () => void;
  onFinishCurrentPart: () => void;
  onRemoveTrackedObject: (objectId: number) => void;
  onRemoveVideoBox: () => void;
  onRemoveVideoPoint: (index: number) => void;
  onRunSegmentation: () => void;
  onSelectObject: (object: TrackedObject) => void;
  onSetHighlightedPoint: (index: number | null) => void;
  onUndoPart: () => void;
  outline: OutlineRing | null;
  outlineParts: OutlineRing[];
  outlineResult: SavedAnnotation | null;
  savedAnnotation: SavedAnnotation | null;
  selectedCocoImageId: number | null;
  tool: Tool;
  totalInferenceMs: number;
  trackedObjects: TrackedObject[];
  videoFrames: Blob[];
  videoMasks: Record<string, Array<string | null>>;
  videoPrompts: Record<number, Record<number, VideoFramePrompts>>;
};

export function PromptSidebar(props: Props) {
  const {
    activeObjectPrompts,
    activeTarget,
    activeTrackedObjectId,
    annotationApproach,
    annotationId,
    annotationProgress,
    annotationSeconds,
    canRun,
    currentVideoFrame,
    datasetError,
    error,
    health,
    healthError,
    highlightedPoint,
    imageMasks,
    imagePrompts,
    inferenceMs,
    inferenceRuns,
    isLoadingCocoImage,
    isPreparingVideo,
    isRunning,
    isSavingAnnotation,
    isSavingOutline,
    layers,
    mask,
    mediaMode,
    onAcceptAnnotation,
    onAddTrackedObject,
    onAnnotationIdChange,
    onClearObjectWork,
    onClearOutline,
    onClosePolygon,
    onDownloadVideoMasks,
    onFinishCurrentPart,
    onRemoveTrackedObject,
    onRemoveVideoBox,
    onRemoveVideoPoint,
    onRunSegmentation,
    onSelectObject,
    onSetHighlightedPoint,
    onUndoPart,
    outline,
    outlineParts,
    outlineResult,
    savedAnnotation,
    selectedCocoImageId,
    tool,
    totalInferenceMs,
    trackedObjects,
    videoFrames,
    videoMasks,
    videoPrompts,
  } = props;

  return (
        <aside className="side-panel">
          <section className="card prompt-card">
            <div className="card-heading">
              <div>
                <p className="eyebrow">
                  {mediaMode === "image" && annotationApproach === "outline"
                    ? "MANUAL OUTLINE"
                    : "PROMPTS"}
                </p>
                <h2>
                  {mediaMode === "image" && annotationApproach === "outline"
                    ? "Draw the outline"
                    : "Guide the mask"}
                </h2>
              </div>
              <span className="count-badge">
                {layers.outline
                  ? outlineParts.length + (outline && outline.length ? 1 : 0)
                  : activeObjectPrompts.points.length +
                    (activeObjectPrompts.box ? 1 : 0)}
              </span>
            </div>
            {/* The primary action sits at the top of the card: with many points the
                list grows, and a button below it kept moving off the bottom of the
                page exactly when it was needed. */}
            {OUTLINE_TOOLS.has(tool) ? (
              <div className="outline-actions">
                <p className="helper-text">
                  {tool === "polygon"
                    ? `Click to place vertices (${outline?.length ?? 0} in this part), then close the shape.`
                    : "Drag to trace one part, then start another if the object is split."}
                  {outlineParts.length > 0 && (
                    <strong>
                      {" "}
                      {outlineParts.length} part{outlineParts.length === 1 ? "" : "s"} kept.
                    </strong>
                  )}
                </p>
                <button
                  className="primary-button"
                  disabled={
                    isSavingOutline ||
                    (outlineParts.length === 0 && (outline?.length ?? 0) < 3) ||
                    activeTarget?.annId === undefined
                  }
                  onClick={onClosePolygon}
                  type="button"
                >
                  {isSavingOutline ? "Saving outline…" : "Score all parts"}
                </button>
                <div className="outline-secondary-actions">
                  <button
                    className="secondary-button"
                    disabled={(outline?.length ?? 0) < 3}
                    onClick={onFinishCurrentPart}
                    type="button"
                  >
                    Add another part
                  </button>
                  <button
                    className="secondary-button"
                    disabled={outlineParts.length === 0}
                    onClick={onUndoPart}
                    type="button"
                  >
                    Undo last part
                  </button>
                  <button
                    className="secondary-button"
                    onClick={onClearOutline}
                    type="button"
                  >
                    Clear outline
                  </button>
                </div>
                {outlineResult && (
                  <p className="evaluation-metrics">
                    Manual condition · IoU{" "}
                    <strong>{outlineResult.iou.toFixed(3)}</strong> · Dice{" "}
                    <strong>{outlineResult.dice.toFixed(3)}</strong>
                    <span>Saved to the polygon evaluation manifest.</span>
                  </p>
                )}
                {annotationSeconds !== null && (
                  <p className="runtime-note">
                    Total annotation time: {annotationSeconds.toFixed(2)}s
                  </p>
                )}
              </div>
            ) : (
              <>
                <div className="sam2-action-block">
                  <button
                    className="primary-button generate-mask-button"
                    disabled={
                      mediaMode === "video"
                        ? !videoFrames.length ||
                          !Object.values(videoPrompts).some((objectPrompts) =>
                            Object.values(objectPrompts).some(
                              (prompt) => prompt.points.length || prompt.box,
                            ),
                          ) ||
                          isRunning ||
                          isPreparingVideo
                        : !canRun
                    }
                    onClick={onRunSegmentation}
                    type="button"
                  >
                    {isRunning ? (
                      <>
                        <span className="spinner" />
                        {mediaMode === "video" ? "Tracking video…" : "Running SAM2…"}
                      </>
                    ) : mediaMode === "video" ? (
                      Object.keys(videoMasks).length
                        ? "Re-track video"
                        : "Track objects through video"
                    ) : (
                      "Generate mask"
                    )}
                  </button>
                  {mediaMode === "image" && mask && annotationSeconds === null && (
                    <button
                      className="secondary-button"
                      disabled={isSavingAnnotation}
                      onClick={onAcceptAnnotation}
                      type="button"
                    >
                      {isSavingAnnotation ? "Saving…" : "Accept annotation"}
                    </button>
                  )}
                  {mediaMode === "video" && Object.keys(videoMasks).length > 0 && (
                    <button
                      className="secondary-button"
                      onClick={onDownloadVideoMasks}
                      type="button"
                    >
                      Download mask frames
                    </button>
                  )}
                </div>
                {mediaMode === "image" && mask && (
                  <p className="runtime-note">
                    SAM2 confidence score <strong>{mask.score.toFixed(3)}</strong>
                  </p>
                )}
                {mediaMode === "image" && savedAnnotation && (
                  <p className="evaluation-metrics">
                    SAM2 condition · IoU{" "}
                    <strong>{savedAnnotation.iou.toFixed(3)}</strong> · Dice{" "}
                    <strong>{savedAnnotation.dice.toFixed(3)}</strong>
                    <span>Saved to the local evaluation manifest.</span>
                  </p>
                )}
                {mediaMode === "image" && savedAnnotation && annotationSeconds !== null && (
                  <p className="runtime-note">
                    Total annotation time: {annotationSeconds.toFixed(2)}s
                  </p>
                )}
                {mediaMode === "image" && inferenceMs !== null && (
                  <p className="runtime-note">
                    Inference: <strong>{(totalInferenceMs / 1000).toFixed(2)}s total</strong>
                    {inferenceRuns > 1 && (
                      <>
                        {" "}
                        across {inferenceRuns} generation trials (last{" "}
                        {(inferenceMs / 1000).toFixed(2)}s)
                      </>
                    )}
                  </p>
                )}
              </>
            )}
            <p className="helper-text">
              {mediaMode === "video"
                ? `Add prompts for ${trackedObjects.find((object) => object.id === activeTrackedObjectId)?.name ?? "this object"} at frame ${currentVideoFrame + 1}.`
                : tool === "box"
                  ? "Drag on the image to draw a rectangle around the selected object."
                  : tool === "polygon"
                    ? "Click to place outline vertices; close the shape to score it."
                    : tool === "freehand"
                      ? "Drag to trace the object's outline, part by part."
                      : tool === "positive"
                        ? "Click the object to add a positive point."
                        : "Click the background to add a negative point."}
            </p>
            <div className="legend">
              {annotationApproach === "outline" ? (
                <span>
                  <i className="legend-line outline-dot" /> Outline
                </span>
              ) : (
                <>
                  <span>
                    <i className="legend-dot positive-dot" /> Object
                  </span>
                  <span>
                    <i className="legend-dot negative-dot" /> Background
                  </span>
                  <span>
                    <i className="legend-box" /> Box
                  </span>
                </>
              )}
            </div>
            <>
              <div className="tracking-object-toolbar">
                  <span>{mediaMode === "video" ? "TRACKED OBJECTS" : "IMAGE OBJECTS"}</span>
                  <button
                    className="small-action-button"
                    disabled={trackedObjects.length >= 20 || isRunning}
                    onClick={onAddTrackedObject}
                    type="button"
                  >
                    + Add object
                  </button>
              </div>
              {annotationProgress && (
                <div className="annotation-progress" aria-label="Annotation completion status">
                  <div className="annotation-progress-row">
                    <span className="annotation-progress-label">SAM2</span>
                    <span className={`annotation-progress-value ${annotationProgress.samDone === annotationProgress.total ? "is-complete" : ""}`}>
                      {annotationProgress.samDone}/{annotationProgress.total}
                      {annotationProgress.samDone === annotationProgress.total ? " done" : ""}
                    </span>
                  </div>
                  <div className="annotation-progress-row">
                    <span className="annotation-progress-label">Manual</span>
                    <span className={`annotation-progress-value ${annotationProgress.outlineDone === annotationProgress.total ? "is-complete" : ""}`}>
                      {annotationProgress.outlineDone}/{annotationProgress.total}
                      {annotationProgress.outlineDone === annotationProgress.total ? " done" : ""}
                    </span>
                  </div>
                  {annotationProgress.samDone === annotationProgress.total &&
                    annotationProgress.outlineDone === annotationProgress.total && (
                      <p className="annotation-progress-complete" role="status">
                        All objects annotated (SAM2 + manual).
                      </p>
                    )}
                </div>
              )}
              <div className="tracking-object-list">
                {trackedObjects.map((object) => {
                  const objectPrompts = imagePrompts[object.id];
                  const objectPromptCount =
                    mediaMode === "video"
                      ? Object.values(videoPrompts[object.id] ?? {}).filter(
                          (prompt) => prompt.points.length || prompt.box,
                        ).length
                      : objectPrompts
                        ? objectPrompts.points.length +
                          (objectPrompts.box ? 1 : 0)
                        : 0;
                  const objectHasWork =
                    mediaMode === "video"
                      ? objectPromptCount > 0
                      : annotationApproach === "outline"
                        ? object.id === activeTrackedObjectId &&
                          (outlineParts.length > 0 || !!outline || !!outlineResult)
                        : !!objectPrompts || !!imageMasks[object.id];
                  return (
                    <div className="tracking-object-row" key={object.id}>
                      <button
                        aria-pressed={activeTrackedObjectId === object.id}
                        className={`tracking-object-button ${activeTrackedObjectId === object.id ? "selected" : ""}`}
                        disabled={isRunning}
                        onClick={() => onSelectObject(object)}
                        type="button"
                      >
                        <i style={{ backgroundColor: object.color }} />
                        {object.name}
                        <span className="object-status">
                          {mediaMode === "video" ? (
                            `${objectPromptCount} frames`
                          ) : (
                            <>
                              <span className={`status-pill ${object.samDone ? "done" : ""}`} title="SAM2 annotation IoU">
                                SAM2 {object.samDone ? "✓" : "·"}
                                {object.samIou !== undefined ? ` ${object.samIou.toFixed(3)}` : ""}
                              </span>
                              <span className={`status-pill ${object.outlineDone ? "done" : ""}`} title="Manual outline annotation IoU">
                                Manual {object.outlineDone ? "✓" : "·"}
                                {object.outlineIou !== undefined ? ` ${object.outlineIou.toFixed(3)}` : ""}
                              </span>
                            </>
                          )}
                        </span>
                      </button>
                      <button
                        aria-label={
                          mediaMode === "video"
                            ? `Remove ${object.name}`
                            : `Clear ${object.name}'s ${
                                annotationApproach === "outline" ? "outline" : "prompts"
                              }`
                        }
                        className="remove-object-button"
                        disabled={
                          mediaMode === "video"
                            ? object.annId !== undefined ||
                              trackedObjects.length <= 1 ||
                              isRunning
                            : !objectHasWork || isRunning
                        }
                        onClick={() => {
                          if (mediaMode === "video") {
                            onRemoveTrackedObject(object.id);
                            return;
                          }
                          onClearObjectWork(object.id);
                        }}
                        title={
                          mediaMode === "video"
                            ? object.annId !== undefined
                              ? "Seeded from ground truth; cannot be removed"
                              : undefined
                            : annotationApproach === "outline"
                              ? "Discard the outline drawn for this object"
                              : "Discard this object's prompts and mask"
                        }
                        type="button"
                      >
                        ×
                      </button>
                    </div>
                  );
                })}
              </div>
              {mediaMode === "video" && (
                <p className="video-prompt-count">
                  Editing{" "}
                  {trackedObjects.find(
                    (object) => object.id === activeTrackedObjectId,
                  )?.name ?? "object"}{" "}
                  at frame {currentVideoFrame + 1}
                  <span>
                    {Object.values(
                      videoPrompts[activeTrackedObjectId] ?? {},
                    ).filter((prompt) => prompt.points.length || prompt.box).length}{" "}
                    prompted frames
                  </span>
                </p>
              )}
              {(layers.promptChips) &&
                (activeObjectPrompts.points.length > 0 ||
                  activeObjectPrompts.box) && (
                <div className="video-prompt-list">
                  {activeObjectPrompts.points.map((point, index) => (
                      <div
                        className={`video-prompt-row ${highlightedPoint === index ? "highlighted" : ""}`}
                        key={`point-${index}`}
                        onClick={() => onSetHighlightedPoint(index)}
                        role="button"
                        tabIndex={0}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            onSetHighlightedPoint(index);
                          }
                        }}
                      >
                        <span>
                          <i
                            className={`legend-dot ${point.label ? "positive-dot" : "negative-dot"}`}
                          />
                          {point.label ? "Object point" : "Background point"}{" "}
                          {index + 1}
                        </span>
                        <button
                          aria-label={`Remove ${point.label ? "object" : "background"} point ${index + 1}`}
                          className="remove-prompt-button"
                          disabled={isRunning}
                          onClick={(event) => {
                            event.stopPropagation();
                            onRemoveVideoPoint(index);
                          }}
                          type="button"
                        >
                          Remove
                        </button>
                      </div>
                    ))}
                  {activeObjectPrompts.box && (
                      <div className="video-prompt-row">
                        <span>
                          <i className="legend-box" />
                          Rectangle
                        </span>
                        <button
                          aria-label="Remove rectangle"
                          className="remove-prompt-button"
                          disabled={isRunning}
                          onClick={onRemoveVideoBox}
                          type="button"
                        >
                          Remove
                        </button>
                      </div>
                  )}
                </div>
              )}
              {mediaMode === "image" &&
                (selectedCocoImageId !== null ? (
                  <p className="annotation-id-field target-object-summary">
                    Target objects <span>(from COCO ground truth)</span>
                    <strong>
                      {activeTarget?.name ?? "—"}
                      {activeTarget?.annId !== undefined
                        ? ` · annotation #${activeTarget.annId}`
                        : ""}
                    </strong>
                  </p>
                ) : (
                  <label className="annotation-id-field">
                    COCO annotation ID <span>(for naming downloads)</span>
                    <input
                      inputMode="numeric"
                      min="1"
                      onChange={(event) => onAnnotationIdChange(event.currentTarget.value)}
                      placeholder="Optional"
                      type="number"
                      value={annotationId}
                    />
                  </label>
                ))}
            </>
            {datasetError && (
              <p className="error-message" role="status">
                COCO samples unavailable: {datasetError}
              </p>
            )}
            {isLoadingCocoImage && (
              <p className="helper-text">Loading COCO image…</p>
            )}
            {health && !health.model.ready && (
              <p className="setup-hint" role="status">
                {!health.model.installed
                  ? "Install SAM2 in the backend environment to enable inference."
                  : !health.model.checkpoint_configured
                    ? "Set SAM2_CHECKPOINT to your downloaded model weights."
                    : "Check the configured SAM2 model and checkpoint."}
              </p>
            )}
            {error && (
              <p className="error-message" role="alert">
                {error}
              </p>
            )}
            {healthError && (
              <p className="error-message" role="status">
                {healthError}
              </p>
            )}
          </section>


        </aside>
  );
}
