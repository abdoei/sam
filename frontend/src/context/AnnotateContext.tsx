import { createContext, useContext } from "react";
import type {
  ChangeEvent,
  Context,
  FormEvent,
  PointerEvent,
  ReactNode,
  RefObject,
} from "react";
import type { VisibleLayers } from "../canvasLayers.mts";
import type {
  AnnotationApproach,
  CocoImage,
  HealthResponse,
  ImageSize,
  MediaMode,
  OutlineRing,
  SavedAnnotation,
  SegmentResponse,
  Tool,
  TrackedObject,
  VideoFramePrompts,
  Viewport,
} from "../types/annotation";

export type AnnotateState = {
  activeObjectPrompts: VideoFramePrompts;
  activeTarget?: TrackedObject;
  activeTrackedObjectId: number;
  annotationApproach: AnnotationApproach;
  annotationId: string;
  annotationProgress: { total: number; samDone: number; outlineDone: number } | null;
  annotationSeconds: number | null;
  canRun: boolean;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  cocoImages: CocoImage[];
  currentVideoFrame: number;
  datasetError: string | null;
  error: string | null;
  file: File | null;
  health: HealthResponse | null;
  healthError: string | null;
  highlightedPoint: number | null;
  imageMasks: Record<number, SegmentResponse>;
  imagePrompts: Record<number, VideoFramePrompts>;
  imageRef: RefObject<HTMLImageElement | null>;
  imageSize: ImageSize | null;
  imageUrl: string | null;
  inferenceMs: number | null;
  inferenceRuns: number;
  isLoadingCocoImage: boolean;
  isPreparingVideo: boolean;
  isRunning: boolean;
  isSavingAnnotation: boolean;
  isSavingOutline: boolean;
  isVideoPlaying: boolean;
  jumpImageId: string;
  layers: VisibleLayers;
  mask: SegmentResponse | null;
  mediaMode: MediaMode;
  outline: OutlineRing | null;
  outlineParts: OutlineRing[];
  outlineResult: SavedAnnotation | null;
  savedAnnotation: SavedAnnotation | null;
  selectedCocoImageId: number | null;
  selectedCocoImageIndex: number;
  showReferenceMask: boolean;
  tool: Tool;
  totalInferenceMs: number;
  trackedObjects: TrackedObject[];
  videoDuration: number | null;
  videoFile: File | null;
  videoFrameInterval: number;
  videoFrames: Blob[];
  videoMasks: Record<string, Array<string | null>>;
  videoPrompts: Record<number, Record<number, VideoFramePrompts>>;
  videoRef: RefObject<HTMLVideoElement | null>;
  selectedVideoSegmentStart: number;
  videoSegmentDuration: number;
  videoSegmentStart: number;
  videoUrl: string | null;
  viewport: Viewport | null;
};

export type AnnotateActions = {
  onAcceptAnnotation: () => void;
  onAddTrackedObject: () => void;
  onAnnotationIdChange: (value: string) => void;
  onCanvasPointerDown: (event: PointerEvent<HTMLCanvasElement>) => void;
  onCanvasPointerMove: (event: PointerEvent<HTMLCanvasElement>) => void;
  onCanvasPointerUp: (event: PointerEvent<HTMLCanvasElement>) => void;
  onClearActiveCondition: () => void;
  onClearObjectWork: (objectId: number) => void;
  onClearOutline: () => void;
  onClosePolygon: () => void;
  onDownloadVideoMasks: () => void;
  onFileChange: (event: ChangeEvent<HTMLInputElement>) => void;
  onFinishCurrentPart: () => void;
  onFitImage: () => void;
  onImageLoad: (size: ImageSize) => void;
  onJumpImageIdChange: (value: string) => void;
  onJumpToImageId: (event: FormEvent) => void;
  onLoadCocoImage: (imageId: number) => void;
  onNavigateCocoSample: (offset: -1 | 1) => void;
  onRemoveTrackedObject: (objectId: number) => void;
  onRemoveVideoBox: () => void;
  onRemoveVideoPoint: (index: number) => void;
  onRunSegmentation: () => void;
  onSampleVideoSegment: (startTime: number) => void;
  onSeekFrame: (frameIndex: number) => void;
  onSelectAnnotationApproach: (approach: AnnotationApproach) => void;
  onSelectImageMode: () => void;
  onSelectObject: (object: TrackedObject) => void;
  onSelectTool: (tool: Tool) => void;
  onSelectVideoMode: () => void;
  onSelectVideoSegmentStart: (startTime: number) => void;
  onSetHighlightedPoint: (index: number | null) => void;
  onToggleReferenceMask: () => void;
  onToggleVideoPlayback: () => void;
  onUndoPart: () => void;
  onVideoChange: (event: ChangeEvent<HTMLInputElement>) => void;
  onVideoEnded: () => void;
  onVideoTimeUpdate: (time: number, paused: boolean) => void;
};

const toolbarStateKeys = [
  "activeTrackedObjectId",
  "annotationApproach",
  "cocoImages",
  "currentVideoFrame",
  "imageMasks",
  "imagePrompts",
  "isLoadingCocoImage",
  "isPreparingVideo",
  "isRunning",
  "jumpImageId",
  "layers",
  "mask",
  "mediaMode",
  "outline",
  "outlineParts",
  "outlineResult",
  "selectedCocoImageId",
  "selectedCocoImageIndex",
  "showReferenceMask",
  "tool",
  "videoFile",
  "videoMasks",
  "videoPrompts",
  "viewport",
] as const;

const toolbarActionKeys = [
  "onClearActiveCondition",
  "onFitImage",
  "onJumpImageIdChange",
  "onJumpToImageId",
  "onLoadCocoImage",
  "onNavigateCocoSample",
  "onSelectAnnotationApproach",
  "onSelectImageMode",
  "onSelectTool",
  "onSelectVideoMode",
  "onToggleReferenceMask",
  "onVideoChange",
] as const;

const stageStateKeys = [
  "canvasRef",
  "currentVideoFrame",
  "file",
  "imageRef",
  "imageSize",
  "imageUrl",
  "isPreparingVideo",
  "isRunning",
  "isVideoPlaying",
  "mediaMode",
  "selectedVideoSegmentStart",
  "tool",
  "videoDuration",
  "videoFile",
  "videoFrames",
  "videoRef",
  "videoSegmentStart",
  "videoUrl",
  "viewport",
] as const;

const stageActionKeys = [
  "onCanvasPointerDown",
  "onCanvasPointerMove",
  "onCanvasPointerUp",
  "onFileChange",
  "onImageLoad",
  "onSampleVideoSegment",
  "onSeekFrame",
  "onSelectVideoSegmentStart",
  "onToggleVideoPlayback",
  "onVideoChange",
  "onVideoEnded",
  "onVideoTimeUpdate",
] as const;

const sidebarStateKeys = [
  "activeObjectPrompts",
  "activeTarget",
  "activeTrackedObjectId",
  "annotationApproach",
  "annotationId",
  "annotationProgress",
  "annotationSeconds",
  "canRun",
  "currentVideoFrame",
  "datasetError",
  "error",
  "health",
  "healthError",
  "highlightedPoint",
  "imageMasks",
  "imagePrompts",
  "inferenceMs",
  "inferenceRuns",
  "isLoadingCocoImage",
  "isPreparingVideo",
  "isRunning",
  "isSavingAnnotation",
  "isSavingOutline",
  "layers",
  "mask",
  "mediaMode",
  "outline",
  "outlineParts",
  "outlineResult",
  "savedAnnotation",
  "selectedCocoImageId",
  "tool",
  "totalInferenceMs",
  "trackedObjects",
  "videoFrames",
  "videoMasks",
  "videoPrompts",
] as const;

const sidebarActionKeys = [
  "onAcceptAnnotation",
  "onAddTrackedObject",
  "onAnnotationIdChange",
  "onClearObjectWork",
  "onClearOutline",
  "onClosePolygon",
  "onDownloadVideoMasks",
  "onFinishCurrentPart",
  "onRemoveTrackedObject",
  "onRemoveVideoBox",
  "onRemoveVideoPoint",
  "onRunSegmentation",
  "onSelectObject",
  "onSetHighlightedPoint",
  "onUndoPart",
] as const;

type ToolbarContextValue = {
  state: Pick<AnnotateState, (typeof toolbarStateKeys)[number]>;
  actions: Pick<AnnotateActions, (typeof toolbarActionKeys)[number]>;
};

type StageContextValue = {
  state: Pick<AnnotateState, (typeof stageStateKeys)[number]>;
  actions: Pick<AnnotateActions, (typeof stageActionKeys)[number]>;
};

type SidebarContextValue = {
  state: Pick<AnnotateState, (typeof sidebarStateKeys)[number]>;
  actions: Pick<AnnotateActions, (typeof sidebarActionKeys)[number]>;
};

const ToolbarContext = createContext<ToolbarContextValue | null>(null);
const StageContext = createContext<StageContextValue | null>(null);
const SidebarContext = createContext<SidebarContextValue | null>(null);

function pick<T, K extends keyof T>(source: T, keys: readonly K[]): Pick<T, K> {
  const result = {} as Pick<T, K>;
  for (const key of keys) result[key] = source[key];
  return result;
}

export function AnnotateProvider({
  state,
  actions,
  children,
}: {
  state: AnnotateState;
  actions: AnnotateActions;
  children: ReactNode;
}) {
  const toolbar: ToolbarContextValue = {
    state: pick(state, toolbarStateKeys),
    actions: pick(actions, toolbarActionKeys),
  };
  const stage: StageContextValue = {
    state: pick(state, stageStateKeys),
    actions: pick(actions, stageActionKeys),
  };
  const sidebar: SidebarContextValue = {
    state: pick(state, sidebarStateKeys),
    actions: pick(actions, sidebarActionKeys),
  };

  return (
    <ToolbarContext.Provider value={toolbar}>
      <StageContext.Provider value={stage}>
        <SidebarContext.Provider value={sidebar}>{children}</SidebarContext.Provider>
      </StageContext.Provider>
    </ToolbarContext.Provider>
  );
}

function useContextValue<T>(context: Context<T | null>, name: string): T {
  const value = useContext(context);
  if (!value) throw new Error(`${name} must be used inside AnnotateProvider`);
  return value;
}

export function useToolbarContext() {
  return useContextValue(ToolbarContext, "useToolbarContext");
}

export function useStageContext() {
  return useContextValue(StageContext, "useStageContext");
}

export function useSidebarContext() {
  return useContextValue(SidebarContext, "useSidebarContext");
}
