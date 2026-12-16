import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { vi } from "vitest";
import { AnnotateProvider } from "../../src/context/AnnotateContext";
import type { AnnotateActions, AnnotateState } from "../../src/context/AnnotateContext";
import type { TrackedObject } from "../../src/types/annotation";

const noop = () => {};

export function makeTrackedObject(overrides: Partial<TrackedObject> = {}): TrackedObject {
  return {
    id: 1,
    name: "Object 1",
    color: "#22c55e",
    ...overrides,
  };
}

export function makeAnnotateState(overrides: Partial<AnnotateState> = {}): AnnotateState {
  const canvasRef = { current: document.createElement("canvas") } as AnnotateState["canvasRef"];
  const imageRef = { current: document.createElement("img") } as AnnotateState["imageRef"];
  const videoRef = { current: document.createElement("video") } as AnnotateState["videoRef"];

  return {
    activeObjectPrompts: { points: [], box: null },
    activeTarget: makeTrackedObject(),
    activeTrackedObjectId: 1,
    annotationApproach: "sam2",
    annotationId: "",
    annotationProgress: null,
    annotationSeconds: null,
    canRun: false,
    canvasRef,
    cocoImages: [],
    currentVideoFrame: 0,
    datasetError: null,
    error: null,
    file: null,
    health: null,
    healthError: null,
    highlightedPoint: null,
    imageMasks: {},
    imagePrompts: {},
    imageRef,
    imageSize: null,
    imageUrl: null,
    inferenceMs: null,
    inferenceRuns: 0,
    isLoadingCocoImage: false,
    isPreparingVideo: false,
    isRunning: false,
    isSavingAnnotation: false,
    isSavingOutline: false,
    isVideoPlaying: false,
    jumpImageId: "",
    layers: {
      prompts: true,
      draftBox: false,
      rings: false,
      masks: true,
      promptChips: true,
      outline: false,
    },
    mask: null,
    mediaMode: "image",
    outline: null,
    outlineParts: [],
    outlineResult: null,
    savedAnnotation: null,
    selectedCocoImageId: null,
    selectedCocoImageIndex: -1,
    showReferenceMask: false,
    tool: "positive",
    totalInferenceMs: 0,
    trackedObjects: [makeTrackedObject()],
    videoDuration: null,
    videoFile: null,
    videoFrames: [],
    videoMasks: {},
    videoPrompts: {},
    videoRef,
    selectedVideoSegmentStart: 0,
    videoSegmentStart: 0,
    videoUrl: null,
    viewport: null,
    ...overrides,
  };
}

export function makeAnnotateActions(overrides: Partial<AnnotateActions> = {}): AnnotateActions {
  return {
    onAcceptAnnotation: vi.fn(),
    onAddTrackedObject: vi.fn(),
    onAnnotationIdChange: vi.fn(),
    onCanvasPointerDown: vi.fn(),
    onCanvasPointerMove: vi.fn(),
    onCanvasPointerUp: vi.fn(),
    onClearActiveCondition: vi.fn(),
    onClearObjectWork: vi.fn(),
    onClearOutline: vi.fn(),
    onClosePolygon: vi.fn(),
    onDownloadVideoMasks: vi.fn(),
    onFileChange: vi.fn(),
    onFinishCurrentPart: vi.fn(),
    onFitImage: vi.fn(),
    onImageLoad: vi.fn(),
    onJumpImageIdChange: vi.fn(),
    onJumpToImageId: vi.fn((event?: { preventDefault?: () => void }) => event?.preventDefault?.()),
    onLoadCocoImage: vi.fn(),
    onNavigateCocoSample: vi.fn(),
    onRemoveTrackedObject: vi.fn(),
    onRemoveVideoBox: vi.fn(),
    onRemoveVideoPoint: vi.fn(),
    onRunSegmentation: vi.fn(),
    onSampleVideoSegment: vi.fn(),
    onSeekFrame: vi.fn(),
    onSelectAnnotationApproach: vi.fn(),
    onSelectImageMode: vi.fn(),
    onSelectObject: vi.fn(),
    onSelectTool: vi.fn(),
    onSelectVideoMode: vi.fn(),
    onSelectVideoSegmentStart: vi.fn(),
    onSetHighlightedPoint: vi.fn(),
    onToggleReferenceMask: vi.fn(),
    onToggleVideoPlayback: vi.fn(),
    onUndoPart: vi.fn(),
    onVideoChange: vi.fn(),
    onVideoEnded: vi.fn(),
    onVideoTimeUpdate: vi.fn(),
    ...overrides,
  };
}

export function renderWithAnnotate(
  ui: ReactElement,
  options: { state?: Partial<AnnotateState>; actions?: Partial<AnnotateActions> } = {},
) {
  const state = makeAnnotateState(options.state);
  const actions = makeAnnotateActions(options.actions);
  const result = render(
    <AnnotateProvider state={state} actions={actions}>
      {ui}
    </AnnotateProvider>,
  );
  return { ...result, state, actions };
}
