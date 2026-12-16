import { createContext, useContext } from "react";
import type {
  ChangeEvent,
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

export type AnnotateContextValue = {
  state: AnnotateState;
  actions: AnnotateActions;
};

const AnnotateContext = createContext<AnnotateContextValue | null>(null);

export function AnnotateProvider({
  value,
  children,
}: {
  value: AnnotateContextValue;
  children: ReactNode;
}) {
  return <AnnotateContext.Provider value={value}>{children}</AnnotateContext.Provider>;
}

export function useAnnotate(): AnnotateContextValue {
  const value = useContext(AnnotateContext);
  if (!value) {
    throw new Error("useAnnotate must be used inside AnnotateProvider");
  }
  return value;
}
