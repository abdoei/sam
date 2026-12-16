import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent } from "react";
import "./App.css";
import { AboutPage } from "./components/AboutPage";
import { TopBar } from "./components/TopBar";
import { AnnotateView } from "./components/AnnotateView";
import { ResultsPage } from "./ResultsPage";
import { SavedMaskPreview } from "./SavedMaskPreview";
import { visibleLayers } from "./canvasLayers.mts";
import {
  INITIAL_TRACKED_OBJECT,
  OUTLINE_TOOLS,
} from "./constants/annotation";
import { useCanvasRenderer } from "./hooks/useCanvasRenderer";
import { useCocoDataset } from "./hooks/useCocoDataset";
import { useHealthStatus } from "./hooks/useHealthStatus";
import { useResultsManager } from "./hooks/useResultsManager";
import { useOutlineEditor } from "./hooks/useOutlineEditor";
import { usePromptEditing } from "./hooks/usePromptEditing";
import { useReferenceMasks } from "./hooks/useReferenceMasks";
import { useAnnotationTimer } from "./hooks/useAnnotationTimer";
import { useImageSegmentation } from "./hooks/useImageSegmentation";
import { useBoxInteraction } from "./hooks/useBoxInteraction";
import { useVideoWorkspace } from "./hooks/useVideoWorkspace";
import { useVideoPlayback } from "./hooks/useVideoPlayback";
import { useObjectLifecycle } from "./hooks/useObjectLifecycle";
import { useMediaSelection } from "./hooks/useMediaSelection";
import { useSavedResultsRestore } from "./hooks/useSavedResultsRestore";
import { zoomViewportFor } from "./targetZoom.mjs";
import type {
  AnnotationApproach,
  AppPage,
  ImageSize,
  MediaMode,
  SavedAnnotation,
  SegmentResponse,
  Tool,
  TrackedObject,
  VideoFramePrompts,
  Viewport,
} from "./types/annotation";
import { createEmptyPrompt } from "./utils/objects";

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [activePage, setActivePage] = useState<AppPage>("annotate");
  const [mediaMode, setMediaMode] = useState<MediaMode>("image");
  // video state/handlers wired via useVideoWorkspace below.
  const [imagePrompts, setImagePrompts] = useState<
    Record<number, VideoFramePrompts>
  >({});
  const [imageMasks, setImageMasks] = useState<Record<number, SegmentResponse>>(
    {},
  );
  const [trackedObjects, setTrackedObjects] = useState<TrackedObject[]>([
    INITIAL_TRACKED_OBJECT,
  ]);
  const [activeTrackedObjectId, setActiveTrackedObjectId] = useState(1);

  const [annotationId, setAnnotationId] = useState("");
  const [selectedCocoImageId, setSelectedCocoImageId] = useState<number | null>(
    null,
  );
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [imageSize, setImageSize] = useState<ImageSize | null>(null);
  const [viewport, setViewport] = useState<Viewport | null>(null);

  const [tool, setTool] = useState<Tool>("positive");
  const [annotationApproach, setAnnotationApproach] =
    useState<AnnotationApproach>("sam2");

  const [mask, setMask] = useState<SegmentResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [savedAnnotation, setSavedAnnotation] =
    useState<SavedAnnotation | null>(null);
  const [isLoadingCocoImage, setIsLoadingCocoImage] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  /** Index of the prompt point highlighted in the list; the last one added by default. */
  const [highlightedPoint, setHighlightedPoint] = useState<number | null>(null);
  /** Image id typed into the jump field, so a chosen image is reachable without
      scrolling a 291-entry dropdown. */
  const [jumpImageId, setJumpImageId] = useState("");
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);
  /** Inference time summed across every mask generation so far for the current object. */
  const [totalInferenceMs, setTotalInferenceMs] = useState(0);
  const [inferenceRuns, setInferenceRuns] = useState(0);
  const [annotationSeconds, setAnnotationSeconds] = useState<number | null>(
    null,
  );

  const { health, healthError } = useHealthStatus();
  const { cocoImages, datasetError, setDatasetError } = useCocoDataset();
  const {
    results,
    isResultsLoading,
    isExporting,
    exportError,
    previewResult,
    setPreviewResult,
    refreshResults,
    downloadResults,
  } = useResultsManager();

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const timer = useAnnotationTimer();

  const clearOutlineDrawingRef = useRef<() => void>(() => {});

  const resetTiming = () => {
    setAnnotationSeconds(null);
    setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
    timer.reset();
  };

  const video = useVideoWorkspace({
    trackedObjects,
    videoRef,
    canvasRef,
    timer,
    onError: setError,
    onSetImageSize: setImageSize,
    onBeforeVideoLoad: () => {
      setMediaMode("video");
      setAnnotationApproach("sam2");
      setTool("positive");
      clearOutlineDrawingRef.current();
      setImagePrompts({});
      setImageMasks({});
      setMask(null);
      setTrackedObjects([INITIAL_TRACKED_OBJECT]);
      setActiveTrackedObjectId(INITIAL_TRACKED_OBJECT.id);
    },
    onResetTiming: resetTiming,
    onSetInferenceMs: setInferenceMs,
    onSetAnnotationSeconds: setAnnotationSeconds,
    onSetIsRunning: setIsRunning,
  });
  const {
    videoFile, videoUrl, videoFrames, videoDuration, videoSegmentStart, selectedVideoSegmentStart,
    videoSegmentDuration, videoFrameInterval, currentVideoFrame, videoPrompts, videoMasks,
    isPreparingVideo, isVideoPlaying,
    setVideoPrompts, setVideoMasks, setCurrentVideoFrame, setSelectedVideoSegmentStart, setIsVideoPlaying,
    handleVideoChange, sampleVideoSegment, runVideoTracking, downloadVideoMasks,
  } = video;
  const { addImagePoint, addVideoPoint, setImageBox, setVideoBox, removeVideoPoint, removeVideoBox } = usePromptEditing({
    mediaMode,
    activeTrackedObjectId,
    currentVideoFrame,
    setVideoPrompts,
    setImagePrompts,
    setImageMasks,
    setVideoMasks,
    setMask,
    setError,
  });
  const activeImagePrompts = imagePrompts[activeTrackedObjectId] ?? createEmptyPrompt();
  const activeVideoFramePrompts = videoPrompts[activeTrackedObjectId]?.[currentVideoFrame] ?? createEmptyPrompt();
  const activeObjectPrompts =
    mediaMode === "video" ? activeVideoFramePrompts : activeImagePrompts;
  // Which condition's marks belong on the canvas, in the panel and on the rows.
  const layers = useMemo(
    () => visibleLayers(mediaMode, annotationApproach),
    [mediaMode, annotationApproach],
  );
  const activeTarget = useMemo(
    () => trackedObjects.find((object) => object.id === activeTrackedObjectId),
    [trackedObjects, activeTrackedObjectId],
  );

  const { showReferenceMask, referenceMaskBase64, flashReferenceMask, toggleReferenceMask } = useReferenceMasks({
    mediaMode,
    selectedCocoImageId,
    activeTargetAnnId: activeTarget?.annId,
    cocoImages,
  });

  const { seekFrame, selectSegmentStart, togglePlayback, handleTimeUpdate } = useVideoPlayback({
    videoRef,
    videoSegmentStart,
    videoSegmentDuration,
    videoFrameInterval,
    videoFrames,
    setCurrentVideoFrame,
    setIsVideoPlaying,
    onError: setError,
  });

  const {
    outlineParts,
    outline,
    outlineResult,
    isSavingOutline,
    clearOutlineDrawing,
    resetOutlineState,
    startPolygonPoint,
    startFreehand,
    moveFreehand,
    endFreehand,
    closePolygon,
    finishCurrentPart,
    undoPart,
  } = useOutlineEditor({
    selectedCocoImageId,
    activeTarget,
    activeTrackedObjectId,
    tool,
    timer,
    onRefreshResults: refreshResults,
    onError: setError,
    onSetAnnotationSeconds: setAnnotationSeconds,
    onMarkOutlineDone: (objectId, iou) => {
      setTrackedObjects((current) =>
        current.map((object) =>
          object.id === objectId ? { ...object, outlineIou: iou, outlineDone: true } : object,
        ),
      );
    },
  });
  clearOutlineDrawingRef.current = clearOutlineDrawing;
  const selectedCocoImageIndex = cocoImages.findIndex(
    (image) => image.id === selectedCocoImageId,
  );
  const annotationProgress = useMemo(() => {
    if (mediaMode !== "image" || selectedCocoImageId === null) return null;
    const total = trackedObjects.length;
    const samDone = trackedObjects.filter((object) => object.samDone).length;
    const outlineDone = trackedObjects.filter((object) => object.outlineDone).length;
    const done =
      annotationApproach === "sam2"
        ? samDone
        : annotationApproach === "outline"
          ? outlineDone
          : samDone;
    return { total, done, samDone, outlineDone };
  }, [annotationApproach, mediaMode, selectedCocoImageId, trackedObjects]);

  const setCanvasError = useCallback((message: string) => setError(message), []);

  // Selecting a row frames that target, since ground-truth locations are never
  // drawn on the image; an object too large to gain from zooming shows the whole
  // image instead.
  function selectTrackedObject(object: TrackedObject) {
    setActiveTrackedObjectId(object.id);
    focusTarget(object);
    flashReferenceMask(object);
    clearOutlineDrawing();
    if (mediaMode === "image") {
      setMask(imageMasks[object.id] ?? null);
    }
  }

  function focusTarget(object: TrackedObject | undefined) {
    if (!object || mediaMode !== "image" || !imageSize) {
      setViewport(null);
      return;
    }
    if (selectedCocoImageId === null || object.annId === undefined) {
      setViewport(null);
      return;
    }
    const annotation = cocoImages
      .find((image) => image.id === selectedCocoImageId)
      ?.annotations.find((item) => item.id === object.annId);
    setViewport(zoomViewportFor(annotation?.bbox ?? null, imageSize));
  }

  useEffect(() => {
    return () => {
      if (imageUrl) URL.revokeObjectURL(imageUrl);
    };
  }, [imageUrl]);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  useEffect(() => {
    if (!imageSize || !canvasRef.current) return;
    if (viewport) {
      canvasRef.current.width = Math.max(1, Math.round(viewport.width));
      canvasRef.current.height = Math.max(1, Math.round(viewport.height));
    } else {
      canvasRef.current.width = imageSize.width;
      canvasRef.current.height = imageSize.height;
    }
  }, [imageSize, mediaMode, videoUrl, viewport]);

  function startAnnotation() {
    timer.start();
    setAnnotationSeconds(null);
  }

  const box = useBoxInteraction({
    canvasRef,
    imageSize,
    viewport,
    mediaMode,
    tool,
    videoRef,
    onPauseVideo: () => setIsVideoPlaying(false),
    onStartAnnotation: startAnnotation,
    onVideoBox: setVideoBox,
    onImageBox: (nextBox) => {
      setImageBox(nextBox);
      setSavedAnnotation(null);
    },
  });
  const { draftBox, imageCoordinates, handleBoxStart, handleBoxMove, handleBoxEnd, resetBox } = box;

  useCanvasRenderer({
    canvasRef,
    imageSize,
    viewport,
    mediaMode,
    layers,
    tool,
    draftBox,
    trackedObjects,
    activeTrackedObjectId,
    imagePrompts,
    imageMasks,
    videoPrompts,
    videoMasks,
    currentVideoFrame,
    outline,
    outlineParts,
    highlightedPoint,
    referenceMaskBase64,
    showReferenceMask,
    onError: setCanvasError,
  });



  const { handleFileChange, loadCocoImage, navigateCocoSample, jumpToImageId } = useMediaSelection({
    cocoImages,
    isLoadingCocoImage,
    jumpImageId,
    selectedCocoImageIndex,
    timer,
    resetBox,
    setActiveTrackedObjectId,
    setAnnotationId,
    setAnnotationSeconds,
    setDatasetError,
    setError,
    setFile,
    setImageMasks,
    setImagePrompts,
    setImageSize,
    setImageUrl,
    setInferenceMs,
    setInferenceRuns,
    setIsLoadingCocoImage,
    setJumpImageId,
    setMask,
    setSavedAnnotation,
    setSelectedCocoImageId,
    setTotalInferenceMs,
    setTrackedObjects,
    setVideoMasks,
    setVideoPrompts,
    setViewport,
  });

  useSavedResultsRestore({
    mediaMode,
    results,
    selectedCocoImageId,
    setTrackedObjects,
  });

  function handleCanvasPointerDown(event: PointerEvent<HTMLCanvasElement>) {
    if (OUTLINE_TOOLS.has(tool)) {
      handleOutlinePointerDown(event);
      return;
    }
    if (tool === "box") {
      handleBoxStart(event);
      return;
    }
    if (event.button !== 0) return;
    const coordinate = imageCoordinates(event);
    if (!coordinate) return;
    startAnnotation();
    if (mediaMode === "video") {
      videoRef.current?.pause();
      setIsVideoPlaying(false);
      addVideoPoint(coordinate, tool === "positive" ? 1 : 0);
      return;
    }
    addImagePoint(coordinate, tool === "positive" ? 1 : 0);
    setSavedAnnotation(null);
    // Highlight the point just placed so the new row in the list is identifiable.
    setHighlightedPoint(imagePrompts[activeTrackedObjectId]?.points.length ?? 0);
  }



  // Outline conditions: delegated to useOutlineEditor (state + scoring). App keeps
  // pointer-coordinate translation and annotation timer start (shared concerns).
  function handleOutlinePointerDown(event: PointerEvent<HTMLCanvasElement>) {
    if (event.button !== 0 || mediaMode !== "image") return;
    const coordinate = imageCoordinates(event);
    if (!coordinate) return;
    startAnnotation();
    if (tool === "freehand") {
      startFreehand(coordinate);
      event.currentTarget.setPointerCapture(event.pointerId);
      return;
    }
    startPolygonPoint(coordinate);
  }

  function handleOutlinePointerMove(event: PointerEvent<HTMLCanvasElement>) {
    const coordinate = imageCoordinates(event);
    if (!coordinate) return;
    moveFreehand(coordinate);
  }

  function handleOutlinePointerUp() {
    endFreehand();
  }

  function clearOutline() {
    resetOutlineState();
  }



  const { addTrackedObject, removeTrackedObject, clearPrompts: clearActivePrompts, clearObjectWork } = useObjectLifecycle({
    trackedObjects,
    activeTrackedObjectId,
    mediaMode,
    annotationApproach,
    currentVideoFrame,
    timer,
    setTrackedObjects,
    setActiveTrackedObjectId,
    setVideoPrompts,
    setVideoMasks,
    setImagePrompts,
    setImageMasks,
    imageMasks,
    setMask,
    setError,
    setInferenceMs,
    setTotalInferenceMs,
    setInferenceRuns,
    setAnnotationSeconds,
    setSavedAnnotation,
    resetBox,
    clearOutline,
  });

  /** Clear whatever the active condition put on the canvas. */
  function clearActiveCondition() {
    if (layers.outline) {
      clearOutline();
      return;
    }
    clearActivePrompts();
  }

  const { isSavingAnnotation, runSegmentation: runImageSegmentation, acceptAnnotation, canRun } = useImageSegmentation({
    file,
    imagePrompts,
    activeTrackedObjectId,
    activeTarget,
    selectedCocoImageId,
    annotationId,
    mask,
    totalInferenceMs,
    inferenceRuns,
    timer,
    onError: setError,
    onSetImageMasks: setImageMasks,
    onSetMask: setMask,
    onSetInferenceMs: setInferenceMs,
    onAddInferenceRun: (ms) => {
      setTotalInferenceMs((current) => current + ms);
      setInferenceRuns((current) => current + 1);
    },
    onSetAnnotationSeconds: setAnnotationSeconds,
    onSetSavedAnnotation: setSavedAnnotation,
    onMarkSamDone: (objectId, iou) => {
      setTrackedObjects((current) =>
        current.map((object) =>
          object.id === objectId ? { ...object, samIou: iou, samDone: true } : object,
        ),
      );
    },
    onRefreshResults: refreshResults,
    isRunning,
    onSetIsRunning: setIsRunning,
  });

  async function runSegmentation() {
    if (mediaMode === "video") {
      await runVideoTracking();
      return;
    }
    await runImageSegmentation();
  }

  return (
    <main className="app-shell">
      <TopBar
        activePage={activePage}
        health={health}
        healthError={healthError}
        onNavigate={(page) => {
          if (page !== "annotate") {
            videoRef.current?.pause();
            setIsVideoPlaying(false);
          }
          setActivePage(page);
          if (page === "results") {
            refreshResults();
          }
        }}
      />

      {activePage === "about" && <AboutPage />}

      {activePage === "results" && (
        <>
          <ResultsPage
            cocoImages={cocoImages}
            exportError={exportError}
            isExporting={isExporting}
            loading={isResultsLoading}
            onExport={() => void downloadResults()}
            onPreview={setPreviewResult}
            results={results}
          />
          {previewResult && (
            <SavedMaskPreview
              onClose={() => setPreviewResult(null)}
              row={previewResult}
            />
          )}
        </>
      )}

      <AnnotateView
        hidden={activePage !== "annotate"}
        device={health?.model.device}
        config={health?.model.config}
        state={{
          activeObjectPrompts,
          activeTarget,
          activeTrackedObjectId,
          annotationApproach,
          annotationId,
          annotationProgress,
          annotationSeconds,
          canRun,
          canvasRef,
          cocoImages,
          currentVideoFrame,
          datasetError,
          error,
          file,
          health,
          healthError,
          highlightedPoint,
          imageMasks,
          imagePrompts,
          imageRef,
          imageSize,
          imageUrl,
          inferenceMs,
          inferenceRuns,
          isLoadingCocoImage,
          isPreparingVideo,
          isRunning,
          isSavingAnnotation,
          isSavingOutline,
          isVideoPlaying,
          jumpImageId,
          layers,
          mask,
          mediaMode,
          outline,
          outlineParts,
          outlineResult,
          savedAnnotation,
          selectedCocoImageId,
          selectedCocoImageIndex,
          showReferenceMask,
          tool,
          totalInferenceMs,
          trackedObjects,
          videoDuration,
          videoFile,
          videoFrames,
          videoMasks,
          videoPrompts,
          videoRef,
          selectedVideoSegmentStart,
          videoSegmentStart,
          videoUrl,
          viewport,
        }}
        actions={{
          onAcceptAnnotation: () => void acceptAnnotation(),
          onAddTrackedObject: addTrackedObject,
          onAnnotationIdChange: setAnnotationId,
          onCanvasPointerDown: handleCanvasPointerDown,
          onCanvasPointerMove: (event) => {
            handleOutlinePointerMove(event);
            handleBoxMove(event);
          },
          onCanvasPointerUp: (event) => {
            handleOutlinePointerUp();
            handleBoxEnd(event);
          },
          onClearActiveCondition: clearActiveCondition,
          onClearObjectWork: clearObjectWork,
          onClearOutline: clearOutline,
          onClosePolygon: () => void closePolygon(),
          onDownloadVideoMasks: downloadVideoMasks,
          onFileChange: handleFileChange,
          onFinishCurrentPart: finishCurrentPart,
          onFitImage: () => setViewport(null),
          onImageLoad: (size) => {
            setImageSize(size);
            if (canvasRef.current) {
              canvasRef.current.width = size.width;
              canvasRef.current.height = size.height;
            }
          },
          onJumpImageIdChange: setJumpImageId,
          onJumpToImageId: jumpToImageId,
          onLoadCocoImage: (imageId) => void loadCocoImage(imageId),
          onNavigateCocoSample: navigateCocoSample,
          onRemoveTrackedObject: removeTrackedObject,
          onRemoveVideoBox: removeVideoBox,
          onRemoveVideoPoint: removeVideoPoint,
          onRunSegmentation: () => void runSegmentation(),
          onSampleVideoSegment: (startTime) => {
            if (videoFile) void sampleVideoSegment(videoFile, startTime);
          },
          onSeekFrame: seekFrame,
          onSelectAnnotationApproach: (approach) => {
            setAnnotationApproach(approach);
            clearOutlineDrawing();
            setTool(approach === "sam2" ? "positive" : "polygon");
          },
          onSelectImageMode: () => {
            videoRef.current?.pause();
            setIsVideoPlaying(false);
            setMediaMode("image");
          },
          onSelectObject: selectTrackedObject,
          onSelectTool: (nextTool) => {
            setTool(nextTool);
            clearOutlineDrawing();
          },
          onSelectVideoMode: () => {
            setMediaMode("video");
            setAnnotationApproach("sam2");
            setTool("positive");
            clearOutlineDrawing();
          },
          onSelectVideoSegmentStart: (startTime) => {
            setSelectedVideoSegmentStart(startTime);
            selectSegmentStart(startTime);
          },
          onSetHighlightedPoint: setHighlightedPoint,
          onToggleReferenceMask: toggleReferenceMask,
          onToggleVideoPlayback: togglePlayback,
          onUndoPart: undoPart,
          onVideoChange: (event) => void handleVideoChange(event),
          onVideoEnded: () => setIsVideoPlaying(false),
          onVideoTimeUpdate: handleTimeUpdate,
        }}
      />
    </main>
  );
}

export default App;
