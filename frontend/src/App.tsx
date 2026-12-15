import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, FormEvent, PointerEvent } from "react";
import "./App.css";
import { AboutPage } from "./components/AboutPage";
import { TopBar } from "./components/TopBar";
import { ResultsPage, type ResultRow, type ResultsResponse } from "./ResultsPage";
import { SavedMaskPreview } from "./SavedMaskPreview";
import { visibleLayers } from "./canvasLayers.mts";
import {
  INITIAL_TRACKED_OBJECT,
  MAX_VIDEO_DURATION_SECONDS,
  OUTLINE_TOOLS,
  POLYGON_CLOSE_DISTANCE,
  FREEHAND_SAMPLE_DISTANCE,
  REFERENCE_MASK_FLASH_MS,
  TOOLS_BY_APPROACH,
  TOOL_ICONS,
  TOOL_LABELS,
  VIDEO_FRAME_INTERVAL_SECONDS,
} from "./constants/annotation";
import { useCanvasRenderer } from "./hooks/useCanvasRenderer";
import { annotationApi } from "./services/annotationApi";
import { extractVideoFrames } from "./services/videoFrameService";
import { zoomViewportFor } from "./targetZoom.mjs";
import type {
  AnnotationApproach,
  AppPage,
  BoxPrompt,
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
} from "./types/annotation";
import { downloadBlob, downloadDataUrl, filenameFromContentDisposition } from "./utils/download";
import { createEmptyPrompt, nextTrackedObject, objectsFromAnnotations } from "./utils/objects";
import { monotonicNow } from "./utils/time";

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [activePage, setActivePage] = useState<AppPage>("annotate");
  const [mediaMode, setMediaMode] = useState<MediaMode>("image");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoFrames, setVideoFrames] = useState<Blob[]>([]);
  const [videoDuration, setVideoDuration] = useState<number | null>(null);
  const [videoSegmentStart, setVideoSegmentStart] = useState(0);
  const [selectedVideoSegmentStart, setSelectedVideoSegmentStart] = useState(0);
  const [videoSegmentDuration, setVideoSegmentDuration] = useState(0);
  const [videoFrameInterval, setVideoFrameInterval] = useState(
    VIDEO_FRAME_INTERVAL_SECONDS,
  );
  const [currentVideoFrame, setCurrentVideoFrame] = useState(0);
  const [videoPrompts, setVideoPrompts] = useState<
    Record<number, Record<number, VideoFramePrompts>>
  >({});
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
  const [videoMasks, setVideoMasks] = useState<
    Record<string, Array<string | null>>
  >({});
  const [isPreparingVideo, setIsPreparingVideo] = useState(false);
  const [isVideoPlaying, setIsVideoPlaying] = useState(false);
  const [annotationId, setAnnotationId] = useState("");
  const [cocoImages, setCocoImages] = useState<CocoImage[]>([]);
  const [selectedCocoImageId, setSelectedCocoImageId] = useState<number | null>(
    null,
  );
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [imageSize, setImageSize] = useState<ImageSize | null>(null);
  const [viewport, setViewport] = useState<Viewport | null>(null);
  const [showReferenceMask, setShowReferenceMask] = useState(false);
  const [referenceMasks, setReferenceMasks] = useState<
    Record<number, Record<number, string>>
  >({});
  const [tool, setTool] = useState<Tool>("positive");
  const [annotationApproach, setAnnotationApproach] =
    useState<AnnotationApproach>("sam2");
  /** One ring per visible piece; parts already drawn persist while a new one is started. */
  const [outlineParts, setOutlineParts] = useState<OutlineRing[]>([]);
  /** The ring currently being drawn, or null. */
  const [outline, setOutline] = useState<OutlineRing | null>(null);
  const drawingOutline = useRef(false);
  /** Result of the most recent polygon/freehand submission. */
  const [outlineResult, setOutlineResult] = useState<SavedAnnotation | null>(null);
  const [isSavingOutline, setIsSavingOutline] = useState(false);
  const [draftBox, setDraftBox] = useState<BoxPrompt | null>(null);
  const [mask, setMask] = useState<SegmentResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const [savedAnnotation, setSavedAnnotation] =
    useState<SavedAnnotation | null>(null);
  const [isLoadingCocoImage, setIsLoadingCocoImage] = useState(false);
  const [isSavingAnnotation, setIsSavingAnnotation] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  /** Index of the prompt point highlighted in the list; the last one added by default. */
  const [highlightedPoint, setHighlightedPoint] = useState<number | null>(null);
  const [results, setResults] = useState<ResultsResponse | null>(null);
  const [isResultsLoading, setIsResultsLoading] = useState(true);
  const [resultsVersion, setResultsVersion] = useState(0);
  const [isExporting, setIsExporting] = useState(false);
  /** Why the last export was refused, shown beside the Export button itself. */
  const [exportError, setExportError] = useState<string | null>(null);
  /** Image id typed into the jump field, so a chosen image is reachable without
      scrolling a 291-entry dropdown. */
  const [jumpImageId, setJumpImageId] = useState("");
  /** Result row whose saved mask is being previewed. */
  const [previewResult, setPreviewResult] = useState<ResultRow | null>(null);
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);
  /** Inference time summed across every mask generation so far for the current object. */
  const [totalInferenceMs, setTotalInferenceMs] = useState(0);
  const [inferenceRuns, setInferenceRuns] = useState(0);
  const [annotationSeconds, setAnnotationSeconds] = useState<number | null>(
    null,
  );
  const imageRef = useRef<HTMLImageElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const boxStart = useRef<{ x: number; y: number } | null>(null);
  const annotationStart = useRef<number | null>(null);
  const referenceFlashTimeout = useRef<number | null>(null);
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

  // Briefly reveal the target's reference mask when its row is chosen, so the
  // annotator can confirm which object the row refers to. The manual toggle is
  // restored afterwards, so a flash never leaves the reference switched on.
  function flashReferenceMask(object: TrackedObject | undefined) {
    if (referenceFlashTimeout.current !== null) {
      window.clearTimeout(referenceFlashTimeout.current);
      referenceFlashTimeout.current = null;
    }
    if (mediaMode !== "image" || object?.annId === undefined) return;

    setShowReferenceMask(true);
    referenceFlashTimeout.current = window.setTimeout(() => {
      setShowReferenceMask(false);
      referenceFlashTimeout.current = null;
    }, REFERENCE_MASK_FLASH_MS);
  }

  useEffect(() => {
    return () => {
      if (referenceFlashTimeout.current !== null) {
        window.clearTimeout(referenceFlashTimeout.current);
      }
    };
  }, []);

  useEffect(() => {
    let active = true;
    annotationApi
      .getHealth()
      .then((result) => {
        if (!active) return;
        setHealth(result);
        setHealthError(null);
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setHealth(null);
        setHealthError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    annotationApi
      .getCocoImages()
      .then((result) => {
        if (!active) return;
        setCocoImages(result.images);
        setDatasetError(null);
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setCocoImages([]);
        setDatasetError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => {
      active = false;
    };
  }, []);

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

  // The reference mask only applies to the currently selected COCO target; derive
  // that rather than remembering to clear it whenever the selection changes.
  const referenceMaskBase64 = useMemo(() => {
    const annId = activeTarget?.annId;
    if (
      !showReferenceMask ||
      mediaMode !== "image" ||
      selectedCocoImageId === null ||
      annId === undefined
    ) {
      return null;
    }
    return referenceMasks[selectedCocoImageId]?.[annId] ?? null;
  }, [activeTarget?.annId, mediaMode, referenceMasks, selectedCocoImageId, showReferenceMask]);

  // Load every ground-truth mask for the selected image as soon as it is chosen,
  // so the reference appears immediately both when the toggle is switched on and
  // during the brief flash after a row is picked.
  useEffect(() => {
    if (mediaMode !== "image" || selectedCocoImageId === null) {
      return;
    }
    const image = cocoImages.find((item) => item.id === selectedCocoImageId);
    if (!image) return;
    const missing = image.annotations.filter(
      (annotation) => !referenceMasks[selectedCocoImageId]?.[annotation.id],
    );
    if (!missing.length) return;

    let active = true;
    void Promise.all(
      missing.map(async (annotation) => {
        const encoded = await annotationApi.getCocoMaskBase64(selectedCocoImageId, annotation.id).catch(() => null);
        return encoded ? ([annotation.id, encoded] as const) : null;
      }),
    ).then((loaded) => {
      if (!active) return;
      const usable = loaded.filter(
        (entry): entry is readonly [number, string] => entry !== null,
      );
      if (!usable.length) return;
      setReferenceMasks((current) => ({
        ...current,
        [selectedCocoImageId]: {
          ...current[selectedCocoImageId],
          ...Object.fromEntries(usable),
        },
      }));
    });
    return () => {
      active = false;
    };
  }, [cocoImages, mediaMode, referenceMasks, selectedCocoImageId, showReferenceMask]);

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

  function imageCoordinates(event: { clientX: number; clientY: number }) {
    const canvas = canvasRef.current;
    if (!canvas || !imageSize) return null;
    const bounds = canvas.getBoundingClientRect();
    // The canvas shows either the whole image or the viewport region of it, so
    // pointer positions scale by whichever region is visible.
    const visibleWidth = viewport?.width ?? imageSize.width;
    const visibleHeight = viewport?.height ?? imageSize.height;
    const originX = viewport?.x ?? 0;
    const originY = viewport?.y ?? 0;
    return {
      x: Math.max(
        0,
        Math.min(
          imageSize.width - 1,
          ((event.clientX - bounds.left) * visibleWidth) / bounds.width + originX,
        ),
      ),
      y: Math.max(
        0,
        Math.min(
          imageSize.height - 1,
          ((event.clientY - bounds.top) * visibleHeight) / bounds.height + originY,
        ),
      ),
    };
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const nextFile = event.currentTarget.files?.[0] ?? null;
    setFile(nextFile);
    setSelectedCocoImageId(null);
    setAnnotationId("");
    setViewport(null);
    setImageUrl(nextFile ? URL.createObjectURL(nextFile) : null);
    setImageSize(null);
    setMask(null);
    setImagePrompts({});
    setImageMasks({});
    setVideoPrompts({});
    setVideoMasks({});
    setTrackedObjects([INITIAL_TRACKED_OBJECT]);
    setActiveTrackedObjectId(INITIAL_TRACKED_OBJECT.id);
    setDraftBox(null);
    boxStart.current = null;
    setError(null);
    setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
    setAnnotationSeconds(null);
    setSavedAnnotation(null);
    annotationStart.current = null;
  }

  async function handleVideoChange(event: ChangeEvent<HTMLInputElement>) {
    const nextFile = event.currentTarget.files?.[0] ?? null;
    if (!nextFile) return;
    if (
      nextFile.type !== "video/mp4" &&
      !nextFile.name.toLowerCase().endsWith(".mp4")
    ) {
      setError("Video mode currently supports MP4 files.");
      return;
    }

    videoRef.current?.pause();
    setIsVideoPlaying(false);
    setMediaMode("video");
    // Video mode has no manual-outline condition: it scores against an image's
    // ground truth, so leaving the outline approach selected would offer tools that
    // cannot be scored.
    setAnnotationApproach("sam2");
    setTool("positive");
    setOutline(null);
    setOutlineParts([]);
    setOutlineResult(null);
    setVideoFile(nextFile);
    setVideoFrames([]);
    setVideoDuration(null);
    setVideoSegmentStart(0);
    setSelectedVideoSegmentStart(0);
    setVideoSegmentDuration(0);
    setVideoMasks({});
    setVideoPrompts({});
    setImagePrompts({});
    setImageMasks({});
    setMask(null);
    setTrackedObjects([INITIAL_TRACKED_OBJECT]);
    setActiveTrackedObjectId(INITIAL_TRACKED_OBJECT.id);
    setCurrentVideoFrame(0);
    setImageSize(null);
    setError(null);
    setAnnotationSeconds(null);
    setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
    annotationStart.current = null;
    const nextUrl = URL.createObjectURL(nextFile);
    setVideoUrl(nextUrl);
    setIsPreparingVideo(true);
    try {
      const sampled = await extractVideoFrames(nextFile, 0);
      setVideoFrames(sampled.frames);
      setImageSize({ width: sampled.width, height: sampled.height });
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
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsPreparingVideo(false);
    }
  }

  async function sampleVideoSegment(fileToSample: File, startTime: number) {
    videoRef.current?.pause();
    setIsVideoPlaying(false);
    setIsPreparingVideo(true);
    setError(null);
    try {
      const sampled = await extractVideoFrames(fileToSample, startTime);
      setVideoFrames(sampled.frames);
      setImageSize({ width: sampled.width, height: sampled.height });
      setVideoFrameInterval(sampled.interval);
      setVideoSegmentStart(startTime);
      setSelectedVideoSegmentStart(startTime);
      setVideoSegmentDuration(sampled.duration);
      setVideoMasks({});
      setVideoPrompts({});
      setCurrentVideoFrame(0);
      setAnnotationSeconds(null);
      setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
      annotationStart.current = null;
      if (canvasRef.current) {
        canvasRef.current.width = sampled.width;
        canvasRef.current.height = sampled.height;
      }
      if (videoRef.current) videoRef.current.currentTime = startTime;
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsPreparingVideo(false);
    }
  }

  async function loadCocoImage(imageId: number) {
    const record = cocoImages.find((image) => image.id === imageId);
    if (!record) return;
    setIsLoadingCocoImage(true);
    setDatasetError(null);
    setViewport(null);
    setShowReferenceMask(false);
    try {
      const nextFile = await annotationApi.getCocoImageFile(imageId, record.file_name);
      setFile(nextFile);
      setSelectedCocoImageId(imageId);
      const seededObjects = objectsFromAnnotations(record.annotations);
      setTrackedObjects(
        seededObjects.length ? seededObjects : [INITIAL_TRACKED_OBJECT],
      );
      setActiveTrackedObjectId(seededObjects[0]?.id ?? INITIAL_TRACKED_OBJECT.id);
      setAnnotationId(record.annotations[0]?.id.toString() ?? "");
      setImageUrl(URL.createObjectURL(nextFile));
      setImageSize(null);
      setImagePrompts({});
      setImageMasks({});
      setVideoPrompts({});
      setVideoMasks({});
      setDraftBox(null);
      boxStart.current = null;
      setMask(null);
      setError(null);
      setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
      setAnnotationSeconds(null);
      setSavedAnnotation(null);
      annotationStart.current = null;
    } catch (reason: unknown) {
      setDatasetError(
        reason instanceof Error ? reason.message : String(reason),
      );
    } finally {
      setIsLoadingCocoImage(false);
    }
  }

  function navigateCocoSample(offset: -1 | 1) {
    if (isLoadingCocoImage) return;
    const image = cocoImages[selectedCocoImageIndex + offset];
    if (image) void loadCocoImage(image.id);
  }

  function jumpToImageId(event: FormEvent) {
    event.preventDefault();
    const typed = jumpImageId.trim();
    if (!typed) return;
    const imageId = Number(typed);
    if (!Number.isInteger(imageId) || imageId <= 0) {
      setError(`“${typed}” is not an image id. Enter a number, for example 33114.`);
      return;
    }
    if (!cocoImages.some((image) => image.id === imageId)) {
      setError(`Image ${imageId} is not in the COCO subset.`);
      return;
    }
    setJumpImageId("");
    void loadCocoImage(imageId);
  }

  function startAnnotation() {
    if (annotationStart.current === null)
      annotationStart.current = monotonicNow();
    setAnnotationSeconds(null);
  }

  // The results page browses every recorded annotation, so it fetches unscoped;
  // it refetches whenever an annotation is accepted or the page is opened.
  useEffect(() => {
    let active = true;
    annotationApi.getResults()
      .then((body) => {
        if (active) setResults(body);
      })
      .catch(() => {
        if (active) setResults(null);
      })
      .finally(() => {
        if (active) setIsResultsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [resultsVersion]);

  // Restore completion state from saved results so previously annotated objects
  // are marked done when an image is opened (prevents repeating work).
  useEffect(() => {
    if (mediaMode !== "image" || selectedCocoImageId === null) return;
    const samDone = new Set<number>();
    const outlineDone = new Set<number>();
    const samIou = new Map<number, number>();
    const outlineIou = new Map<number, number>();
    for (const entry of results?.methods ?? []) {
      for (const row of entry.results) {
        if (row.image_id !== selectedCocoImageId) continue;
        if (entry.method === "sam2") {
          samDone.add(row.ann_id);
          samIou.set(row.ann_id, row.iou);
        }
        if (entry.method === "polygon") {
          outlineDone.add(row.ann_id);
          outlineIou.set(row.ann_id, row.iou);
        }
      }
    }
    setTrackedObjects((current) =>
      current.map((object) => {
        if (object.annId === undefined) return object;
        const nextSamDone = samDone.has(object.annId);
        const nextOutlineDone = outlineDone.has(object.annId);
        const nextSamIou = samIou.get(object.annId);
        const nextOutlineIou = outlineIou.get(object.annId);
        if (
          object.samDone === nextSamDone &&
          object.outlineDone === nextOutlineDone &&
          object.samIou === nextSamIou &&
          object.outlineIou === nextOutlineIou
        ) {
          return object;
        }
        return {
          ...object,
          samDone: nextSamDone,
          outlineDone: nextOutlineDone,
          samIou: nextSamIou,
          outlineIou: nextOutlineIou,
        };
      }),
    );
  }, [mediaMode, results, selectedCocoImageId]);

  async function downloadResults() {
    setIsExporting(true);
    setExportError(null);
    try {
      const { blob, response } = await annotationApi.exportResults();
      downloadBlob(
        blob,
        filenameFromContentDisposition(response.headers.get("content-disposition"), "annotations.zip"),
      );
    } catch (reason: unknown) {
      // The reason goes next to the button that was pressed. The annotate view's
      // banner is hidden while the results page is open, so routing it there made a
      // refused export look like a click that did nothing.
      setExportError(
        reason instanceof Error ? `Export failed: ${reason.message}` : "Export failed.",
      );
      // A refusal usually means the page is showing records the backend no longer
      // has; refetch so the summary and the button agree with what is on disk.
      setResultsVersion((current) => current + 1);
    } finally {
      setIsExporting(false);
    }
  }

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
      setVideoPrompts((current) => {
        const prompt = current[activeTrackedObjectId]?.[currentVideoFrame] ?? {
          points: [],
          box: null,
        };
        return {
          ...current,
          [activeTrackedObjectId]: {
            ...current[activeTrackedObjectId],
            [currentVideoFrame]: {
            ...prompt,
            points: [
              ...prompt.points,
              { ...coordinate, label: tool === "positive" ? 1 : 0 },
            ],
            },
          },
        };
      });
      setVideoMasks({});
      setError(null);
      return;
    }
    setImagePrompts((current) => {
      const prompt = current[activeTrackedObjectId] ?? { points: [], box: null };
      return {
        ...current,
        [activeTrackedObjectId]: {
          ...prompt,
          points: [
            ...prompt.points,
            { ...coordinate, label: tool === "positive" ? 1 : 0 },
          ],
        },
      };
    });
    setImageMasks({});
    setMask(null);
    setSavedAnnotation(null);
    setError(null);
    // Highlight the point just placed so the new row in the list is identifiable.
    setHighlightedPoint(imagePrompts[activeTrackedObjectId]?.points.length ?? 0);
  }

  function handleBoxStart(event: PointerEvent<HTMLCanvasElement>) {
    if (tool !== "box") return;
    const coordinate = imageCoordinates(event);
    if (!coordinate) return;
    if (mediaMode === "video") {
      videoRef.current?.pause();
      setIsVideoPlaying(false);
    }
    startAnnotation();
    boxStart.current = coordinate;
    setDraftBox({
      x0: coordinate.x,
      y0: coordinate.y,
      x1: coordinate.x,
      y1: coordinate.y,
    });
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  // Outline conditions: the annotator draws the boundary themselves. Polygon adds a
  // vertex per click; freehand samples the pointer while dragging. Both feed the
  // same submission, and the timer runs from the first press just as it does for
  // SAM2, so the two conditions are measured identically.
  function handleOutlinePointerDown(event: PointerEvent<HTMLCanvasElement>) {
    if (event.button !== 0 || mediaMode !== "image") return;
    const coordinate = imageCoordinates(event);
    if (!coordinate) return;
    if (tool === "freehand") {
      // Each drag is one part; parts already finished stay on screen and counted.
      startAnnotation();
      drawingOutline.current = true;
      setOutline([coordinate]);
      setOutlineResult(null);
      event.currentTarget.setPointerCapture(event.pointerId);
      return;
    }
    // Polygon: each click appends a vertex; clicking near the first closes it and
    // keeps it as a finished part so the next click can start another.
    startAnnotation();
    setOutlineResult(null);
    setError(null);
    setOutline((current) => {
      const points = current ?? [];
      if (points.length >= 3) {
        const first = points[0];
        if (Math.hypot(first.x - coordinate.x, first.y - coordinate.y) <= POLYGON_CLOSE_DISTANCE) {
          return points;
        }
      }
      return [...points, coordinate];
    });
  }

  function handleOutlinePointerMove(event: PointerEvent<HTMLCanvasElement>) {
    if (tool !== "freehand" || !drawingOutline.current) return;
    const coordinate = imageCoordinates(event);
    if (!coordinate) return;
    setOutline((current) => {
      if (!current?.length) return current;
      const last = current[current.length - 1];
      // Sample sparsely: a dense trace is slow to draw and is simplified server-side
      // anyway, so sub-pixel steps add nothing but CPU.
      if (Math.hypot(last.x - coordinate.x, last.y - coordinate.y) < FREEHAND_SAMPLE_DISTANCE) {
        return current;
      }
      return [...current, coordinate];
    });
  }

  function handleOutlinePointerUp() {
    if (tool !== "freehand" || !drawingOutline.current) return;
    drawingOutline.current = false;
    // A finished drag becomes a part, so the next drag adds another piece.
    setOutline((current) => {
      if (current && current.length >= 3) {
        setOutlineParts((parts) => [...parts, current]);
      }
      return null;
    });
  }

  /** Rings that count towards the score: finished parts plus one in progress. */
  function outlineRings(): { x: number; y: number }[][] {
    const rings = [...outlineParts];
    if (outline && outline.length >= 3) rings.push(outline);
    return rings;
  }

  function closePolygon() {
    const rings = outlineRings();
    if (!rings.length) {
      setError("Draw at least one part before scoring.");
      return;
    }
    void submitOutline(rings);
  }

  /** Keep the current ring as a part so another disconnected piece can be drawn. */
  function finishCurrentPart() {
    if (!outline || outline.length < 3) {
      setError("A part needs at least three points.");
      return;
    }
    setOutlineParts((parts) => [...parts, outline]);
    setOutline(null);
    setError(null);
  }

  function undoPart() {
    setOutlineParts((parts) => parts.slice(0, -1));
  }

  function clearOutline() {
    setOutlineParts([]);
    setOutline(null);
    setOutlineResult(null);
    setError(null);
    annotationStart.current = null;
    setAnnotationSeconds(null);
  }

  async function submitOutline(rings: { x: number; y: number }[][]) {
    if (!rings.length) return;
    if (selectedCocoImageId === null || activeTarget?.annId === undefined) {
      setError("Select a COCO object row before scoring an outline.");
      return;
    }
    if (annotationStart.current === null) return;
    const elapsedSeconds = (monotonicNow() - annotationStart.current) / 1000;
    setIsSavingOutline(true);
    setError(null);
    try {
      const body = await annotationApi.savePolygonAnnotation({
        image_id: selectedCocoImageId,
        annotation_id: activeTarget.annId,
        elapsed_seconds: elapsedSeconds,
        parts: rings.map((ring) => ring.map((point) => [point.x, point.y])),
        mode: tool === "freehand" ? "freehand" : "polygon",
      });
      if (!("iou" in body) || !("dice" in body)) {
        throw new Error("The backend response did not contain evaluation metrics.");
      }
      setOutlineResult(body);
      setResultsVersion((current) => current + 1);
      setAnnotationSeconds(elapsedSeconds);
      setTrackedObjects((current) =>
        current.map((object) =>
          object.id === activeTrackedObjectId
            ? { ...object, outlineIou: body.iou, outlineDone: true }
            : object,
        ),
      );
      annotationStart.current = null;
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsSavingOutline(false);
    }
  }

  function handleBoxMove(event: PointerEvent<HTMLCanvasElement>) {
    const start = boxStart.current;
    const coordinate = imageCoordinates(event);
    if (!start || !coordinate) return;
    setDraftBox({
      x0: Math.min(start.x, coordinate.x),
      y0: Math.min(start.y, coordinate.y),
      x1: Math.max(start.x, coordinate.x),
      y1: Math.max(start.y, coordinate.y),
    });
  }

  function handleBoxEnd(event: PointerEvent<HTMLCanvasElement>) {
    const start = boxStart.current;
    const coordinate = imageCoordinates(event);
    if (!start || !coordinate) return;
    boxStart.current = null;
    setDraftBox(null);
    const nextBox = {
      x0: Math.min(start.x, coordinate.x),
      y0: Math.min(start.y, coordinate.y),
      x1: Math.max(start.x, coordinate.x),
      y1: Math.max(start.y, coordinate.y),
    };
    if (nextBox.x1 - nextBox.x0 < 3 || nextBox.y1 - nextBox.y0 < 3) return;
    if (mediaMode === "video") {
      setVideoPrompts((current) => ({
        ...current,
        [activeTrackedObjectId]: {
          ...current[activeTrackedObjectId],
          [currentVideoFrame]: {
            ...(current[activeTrackedObjectId]?.[currentVideoFrame] ?? {
              points: [],
              box: null,
            }),
            box: nextBox,
          },
        },
      }));
      setVideoMasks({});
      setError(null);
      return;
    }
    setImagePrompts((current) => ({
      ...current,
      [activeTrackedObjectId]: {
        ...(current[activeTrackedObjectId] ?? { points: [], box: null }),
        box: nextBox,
      },
    }));
    setImageMasks({});
    setMask(null);
    setSavedAnnotation(null);
    setError(null);
  }

  function addTrackedObject() {
    if (trackedObjects.length >= 20) {
      setError("Video tracking supports at most 20 objects.");
      return;
    }
    const object = nextTrackedObject(trackedObjects);
    setTrackedObjects((current) => [...current, object]);
    setActiveTrackedObjectId(object.id);
    setMask(null);
    setError(null);
  }

  function removeTrackedObject(objectId: number) {
    if (trackedObjects.length <= 1) {
      setError("At least one tracked object is required.");
      return;
    }
    const remaining = trackedObjects.filter((object) => object.id !== objectId);
    setTrackedObjects(remaining);
    if (activeTrackedObjectId === objectId) {
      setActiveTrackedObjectId(remaining[0].id);
    }
    setVideoPrompts((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setVideoMasks((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setImagePrompts((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setImageMasks((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    if (activeTrackedObjectId === objectId) {
      setMask(imageMasks[remaining[0].id] ?? null);
    }
    setError(null);
  }

  function removeVideoPoint(pointIndex: number) {
    if (mediaMode === "image") {
      setImagePrompts((current) => {
        const prompt = current[activeTrackedObjectId];
        if (!prompt) return current;
        const points = prompt.points.filter((_, index) => index !== pointIndex);
        const nextPrompts = { ...current };
        if (!points.length && !prompt.box) {
          delete nextPrompts[activeTrackedObjectId];
        } else {
          nextPrompts[activeTrackedObjectId] = { ...prompt, points };
        }
        return nextPrompts;
      });
      setImageMasks({});
      setMask(null);
      return;
    }
    setVideoPrompts((current) => {
      const framePrompts = current[activeTrackedObjectId]?.[currentVideoFrame];
      if (!framePrompts) return current;
      const points = framePrompts.points.filter((_, index) => index !== pointIndex);
      const nextFramePrompts = { ...framePrompts, points };
      const nextObjectPrompts = { ...current[activeTrackedObjectId] };
      if (!points.length && !nextFramePrompts.box) {
        delete nextObjectPrompts[currentVideoFrame];
      } else {
        nextObjectPrompts[currentVideoFrame] = nextFramePrompts;
      }
      return {
        ...current,
        [activeTrackedObjectId]: nextObjectPrompts,
      };
    });
    setVideoMasks({});
  }

  function removeVideoBox() {
    if (mediaMode === "image") {
      setImagePrompts((current) => {
        const prompt = current[activeTrackedObjectId];
        if (!prompt) return current;
        const nextPrompts = { ...current };
        if (!prompt.points.length) {
          delete nextPrompts[activeTrackedObjectId];
        } else {
          nextPrompts[activeTrackedObjectId] = { ...prompt, box: null };
        }
        return nextPrompts;
      });
      setImageMasks({});
      setMask(null);
      return;
    }
    setVideoPrompts((current) => {
      const framePrompts = current[activeTrackedObjectId]?.[currentVideoFrame];
      if (!framePrompts) return current;
      const nextObjectPrompts = { ...current[activeTrackedObjectId] };
      if (!framePrompts.points.length) {
        delete nextObjectPrompts[currentVideoFrame];
      } else {
        nextObjectPrompts[currentVideoFrame] = { ...framePrompts, box: null };
      }
      return {
        ...current,
        [activeTrackedObjectId]: nextObjectPrompts,
      };
    });
    setVideoMasks({});
  }

  function clearPrompts() {
    boxStart.current = null;
    setDraftBox(null);
    if (mediaMode === "video") {
      setVideoPrompts((current) => {
        const next = { ...current };
        const objectPrompts = { ...next[activeTrackedObjectId] };
        delete objectPrompts[currentVideoFrame];
        next[activeTrackedObjectId] = objectPrompts;
        return next;
      });
      setVideoMasks({});
      setError(null);
      setInferenceMs(null);
      setTotalInferenceMs(0);
      setInferenceRuns(0);
      setAnnotationSeconds(null);
      annotationStart.current = null;
      return;
    }
    setImagePrompts((current) => {
      const next = { ...current };
      delete next[activeTrackedObjectId];
      return next;
    });
    setImageMasks((current) => {
      const next = { ...current };
      delete next[activeTrackedObjectId];
      return next;
    });
    setMask(null);
    setError(null);
    setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
    setAnnotationSeconds(null);
    setSavedAnnotation(null);
    annotationStart.current = null;
    // The row shows the score the cleared mask earned; leaving it there claims a
    // result that no longer exists.
    setTrackedObjects((current) =>
      current.map((object) =>
        object.id === activeTrackedObjectId ? { ...object, samIou: undefined, samDone: false } : object,
      ),
    );
  }

  /** Clear whatever the active condition put on the canvas. */
  function clearActiveCondition() {
    if (layers.outline) {
      clearOutline();
      return;
    }
    clearPrompts();
  }

  /** Reset one target's work without switching away from it. */
  function clearObjectWork(objectId: number) {
    setImagePrompts((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setImageMasks((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setTrackedObjects((current) =>
      current.map((object) => {
        if (object.id !== objectId) return object;
        // Clear only the active condition's completion marker.
        if (annotationApproach === "outline") {
          return { ...object, outlineIou: undefined, outlineDone: false };
        }
        return { ...object, samIou: undefined, samDone: false };
      }),
    );
    if (objectId !== activeTrackedObjectId) return;
    setMask(null);
    setError(null);
    setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
    setAnnotationSeconds(null);
    setSavedAnnotation(null);
    annotationStart.current = null;
    if (annotationApproach === "outline") clearOutline();
  }

  async function runSegmentation() {
    if (mediaMode === "video") {
      await runVideoTracking();
      return;
    }
    if (!file) return;
    const promptedObjects = Object.entries(imagePrompts).filter(
      ([, prompt]) => prompt.points.length > 0 || prompt.box !== null,
    );
    if (!promptedObjects.length) return;
    setIsRunning(true);
    setError(null);
    setImageMasks({});
    setMask(null);
    const started = monotonicNow();
    try {
      const results = await Promise.all(
        promptedObjects.map(async ([objectId, prompt]) => {
          const form = new FormData();
          form.append("image", file);
          form.append(
            "prompt",
            JSON.stringify({
              points: prompt.points,
              box: prompt.box
                ? [prompt.box.x0, prompt.box.y0, prompt.box.x1, prompt.box.y1]
                : null,
            }),
          );
          const body = await annotationApi.segment(form);
          if (!("mask_png_base64" in body)) {
            throw new Error("The backend response did not contain a mask.");
          }
          return [Number(objectId), body] as const;
        }),
      );
      const masksByObject = Object.fromEntries(results) as Record<
        number,
        SegmentResponse
      >;
      setImageMasks(masksByObject);
      setMask(masksByObject[activeTrackedObjectId] ?? null);
      const elapsed = monotonicNow() - started;
      setInferenceMs(elapsed);
      // Accumulate: finding a good mask takes several trials, and the reported cost
      // must be the total model time spent, not just the last run.
      setTotalInferenceMs((current) => current + elapsed);
      setInferenceRuns((current) => current + 1);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsRunning(false);
    }
  }

  async function runVideoTracking() {
    const keyframes = Object.entries(videoPrompts).flatMap(
      ([objectId, objectPrompts]) =>
        Object.entries(objectPrompts).map(([frameIndex, prompt]) => ({
          frame_index: Number(frameIndex),
          object_id: Number(objectId),
          prompt: {
            points: prompt.points,
            box: prompt.box
              ? [prompt.box.x0, prompt.box.y0, prompt.box.x1, prompt.box.y1]
              : null,
          },
        })),
    ).filter(({ prompt }) => prompt.points.length > 0 || prompt.box !== null);
    if (!videoFrames.length || !keyframes.length) return;
    const promptedObjectIds = new Set(keyframes.map(({ object_id }) => object_id));

    setIsRunning(true);
    setError(null);
    const started = monotonicNow();
    const form = new FormData();
    videoFrames.forEach((frame, frameIndex) => {
      form.append("frames", frame, `frame-${frameIndex.toString().padStart(5, "0")}.jpg`);
    });
    form.append("keyframes", JSON.stringify(keyframes));
    try {
      const body = await annotationApi.trackVideo(form);
      if (
        !("mask_png_base64" in body) ||
        Object.keys(body.mask_png_base64).length !== promptedObjectIds.size ||
        Object.values(body.mask_png_base64).some(
          (masks) => masks.length !== videoFrames.length,
        )
      ) {
        throw new Error("The video tracker returned an incomplete mask sequence.");
      }
      setVideoMasks(body.mask_png_base64);
      setInferenceMs(monotonicNow() - started);
      if (annotationStart.current !== null) {
        setAnnotationSeconds((monotonicNow() - annotationStart.current) / 1000);
        annotationStart.current = null;
      }
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsRunning(false);
    }
  }

  function downloadVideoMasks() {
    Object.entries(videoMasks).forEach(([objectId, objectMasks]) => {
      const objectName =
        trackedObjects.find((object) => object.id === Number(objectId))?.name ?? `Object-${objectId}`;
      objectMasks.forEach((encodedMask, frameIndex) => {
        if (!encodedMask) return;
        downloadDataUrl(
          `data:image/png;base64,${encodedMask}`,
          `${videoFile?.name.replace(/\.mp4$/i, "") ?? "video"}-${objectName.replace(/\s+/g, "-").toLowerCase()}-mask-${frameIndex.toString().padStart(5, "0")}.png`,
        );
      });
    });
  }

  function downloadMask() {
    if (!mask) return;
    const name = annotationId.trim() || file?.name.replace(/\.[^.]+$/, "") || "mask";
    downloadDataUrl(`data:image/png;base64,${mask.mask_png_base64}`, `${name}-sam2-mask.png`);
  }

  async function acceptAnnotation() {
    if (annotationStart.current === null) return;
    const elapsedSeconds = (monotonicNow() - annotationStart.current) / 1000;
    const activeObject = trackedObjects.find(
      (object) => object.id === activeTrackedObjectId,
    );
    const targetAnnotationId = activeObject?.annId ?? Number(annotationId);
    if (selectedCocoImageId !== null && targetAnnotationId) {
      const prompts = imagePrompts[activeTrackedObjectId] ?? {
        points: [],
        box: null,
      };
      setIsSavingAnnotation(true);
      setError(null);
      try {
        const body = await annotationApi.saveAnnotation({
          image_id: selectedCocoImageId,
          annotation_id: targetAnnotationId,
          elapsed_seconds: elapsedSeconds,
          // Total model time across every generation trial for this object, so the
          // stored cost reflects the trials needed to reach an acceptable mask.
          inference_seconds: totalInferenceMs / 1000,
          inference_runs: inferenceRuns,
          mask_png_base64: mask?.mask_png_base64,
          prompt: {
            points: prompts.points,
            box: prompts.box ? [prompts.box.x0, prompts.box.y0, prompts.box.x1, prompts.box.y1] : null,
          },
        });
        if (!("iou" in body) || !("dice" in body)) {
          throw new Error(
            "The backend response did not contain evaluation metrics.",
          );
        }
        setSavedAnnotation(body);
        setResultsVersion((current) => current + 1);
        setAnnotationSeconds(elapsedSeconds);
        setTrackedObjects((current) =>
          current.map((object) =>
            object.id === activeTrackedObjectId
              ? { ...object, samIou: body.iou, samDone: true }
              : object,
          ),
        );
        annotationStart.current = null;
      } catch (reason: unknown) {
        setError(reason instanceof Error ? reason.message : String(reason));
      } finally {
        setIsSavingAnnotation(false);
      }
    } else {
      setAnnotationSeconds(elapsedSeconds);
      annotationStart.current = null;
    }
  }

  const canRun = Boolean(
    file &&
      Object.values(imagePrompts).some((prompt) => prompt.points.length || prompt.box) &&
      !isRunning,
  );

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
            setResultsVersion((current) => current + 1);
          }
        }}
      />

      {activePage === "about" && <AboutPage />}

      {activePage === "results" && (
        <>
          <ResultsPage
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

      <div className="annotator-view" hidden={activePage !== "annotate"}>
      <section className="intro">
        <div>
          <p className="eyebrow">INTERACTIVE SEGMENTATION · MILESTONE 2</p>
          <h1>Label with a few prompts.</h1>
          <p className="subtitle">
            Prompt SAM2 with clicks or a box, or draw the outline yourself. Both
            score against the same ground truth for comparison.
          </p>
        </div>
      </section>

      <div className="workspace">
        <section className="canvas-panel" aria-label="Image annotation canvas">
          <div className="canvas-toolbar">
            <section className="toolbar-section toolbar-mode-section">
              <span className="toolbar-section-label">Mode &amp; approach</span>
              <div className="toolbar-section-controls">
                <div className="mode-group" role="group" aria-label="Annotation mode">
                  <button
                    aria-pressed={mediaMode === "image"}
                    className={`mode-button ${mediaMode === "image" ? "selected" : ""}`}
                    onClick={() => {
                      videoRef.current?.pause();
                      setIsVideoPlaying(false);
                      setMediaMode("image");
                    }}
                    type="button"
                  >
                    Image
                  </button>
                  <button
                    aria-pressed={mediaMode === "video"}
                    className={`mode-button ${mediaMode === "video" ? "selected" : ""}`}
                    onClick={() => {
                      setMediaMode("video");
                      setAnnotationApproach("sam2");
                      setTool("positive");
                      setOutline(null);
                      setOutlineParts([]);
                      setOutlineResult(null);
                    }}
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
                        onClick={() => {
                          setAnnotationApproach(approach);
                          // Each approach keeps its own tools; leaving the outline state
                          // behind would score rings drawn for the other condition.
                          setOutline(null);
                          setOutlineParts([]);
                          setOutlineResult(null);
                          setTool(approach === "sam2" ? "positive" : "polygon");
                        }}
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
                  aria-label={
                    annotationApproach === "sam2" ? "Prompt tool" : "Outline tool"
                  }
                >
                  {TOOLS_BY_APPROACH[annotationApproach].map((nextTool) => (
                    <button
                      className={`tool-button ${tool === nextTool ? "selected" : ""}`}
                      key={nextTool}
                      onClick={() => {
                        setTool(nextTool);
                        setOutline(null);
                        setOutlineParts([]);
                        setOutlineResult(null);
                      }}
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
                        onClick={() => navigateCocoSample(-1)}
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
                            if (event.currentTarget.value)
                              void loadCocoImage(Number(event.currentTarget.value));
                          }}
                          value={selectedCocoImageId ?? ""}
                        >
                          <option value="">
                            {cocoImages.length ? "Select image…" : "Dataset unavailable"}
                          </option>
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
                        onClick={() => navigateCocoSample(1)}
                        type="button"
                      >
                        Next
                      </button>
                    </div>
                    <form className="coco-jump" onSubmit={jumpToImageId}>
                      <label className="coco-jump-label" htmlFor="coco-jump-id">
                        Jump to id
                      </label>
                      <div className="coco-jump-row">
                        <input
                          disabled={!cocoImages.length || isLoadingCocoImage}
                          id="coco-jump-id"
                          inputMode="numeric"
                          onChange={(event) => setJumpImageId(event.currentTarget.value)}
                          placeholder="e.g. 33114"
                          type="text"
                          value={jumpImageId}
                        />
                        <button
                          className="coco-jump-button"
                          disabled={
                            !cocoImages.length ||
                            isLoadingCocoImage ||
                            !jumpImageId.trim()
                          }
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
                      onChange={(event) => void handleVideoChange(event)}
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
                  <button
                    className="small-action-button"
                    onClick={() => setViewport(null)}
                    type="button"
                  >
                    Fit image
                  </button>
                )}
                {mediaMode === "image" && selectedCocoImageId !== null && (
                  <button
                    aria-pressed={showReferenceMask}
                    className={`small-action-button ${showReferenceMask ? "selected" : ""}`}
                    onClick={() => {
                      // Cancel the pending flash so the explicit toggle takes effect.
                      if (referenceFlashTimeout.current !== null) {
                        window.clearTimeout(referenceFlashTimeout.current);
                        referenceFlashTimeout.current = null;
                      }
                      setShowReferenceMask((current) => !current);
                    }}
                    title="Show the COCO ground-truth mask for this object"
                    type="button"
                  >
                    {showReferenceMask ? "Hide reference mask" : "Show reference mask"}
                  </button>
                )}
                <button
                  className="text-button"
                  onClick={clearActiveCondition}
                  type="button"
                  title={
                    layers.outline
                      ? "Discard the outline drawn for this object"
                      : "Discard the prompts and mask for this object"
                  }
                  disabled={
                    layers.outline
                      ? !outline &&
                        outlineParts.length === 0 &&
                        !outlineResult
                      : mediaMode === "video"
                        ? !videoPrompts[activeTrackedObjectId]?.[currentVideoFrame] &&
                          !Object.keys(videoMasks).length
                        : !imagePrompts[activeTrackedObjectId] &&
                          !imageMasks[activeTrackedObjectId] &&
                          !mask
                  }
                >
                  {layers.outline ? "Clear outline" : "Clear prompts"}
                </button>
              </div>
            </section>
          </div>

          <div
            className={`image-stage ${mediaMode === "video" ? "video-stage" : ""} ${(mediaMode === "image" ? imageUrl : videoUrl) ? "has-image" : ""}`}
          >
            {mediaMode === "image" && imageUrl ? (
              <div
                className={`media-layer ${viewport ? "is-zoomed" : ""}`}
                style={
                  viewport
                    ? {
                        aspectRatio: `${viewport.width} / ${viewport.height}`,
                        width: "100%",
                      }
                    : undefined
                }
              >
                <img
                  alt="Selected image for segmentation"
                  className="source-image"
                  onLoad={(event) => {
                    const target = event.currentTarget;
                    const size = {
                      width: target.naturalWidth,
                      height: target.naturalHeight,
                    };
                    setImageSize(size);
                    if (canvasRef.current) {
                      canvasRef.current.width = size.width;
                      canvasRef.current.height = size.height;
                    }
                  }}
                  ref={imageRef}
                  src={imageUrl}
                  style={
                    viewport && imageSize
                      ? {
                          // Scaled up and offset inside the clipped media layer so
                          // exactly the viewport region shows; the canvas scales
                          // with it and keeps its one-to-one overlay.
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
                  onPointerDown={handleCanvasPointerDown}
                  onPointerMove={(event) => {
                    handleOutlinePointerMove(event);
                    handleBoxMove(event);
                  }}
                  onPointerUp={(event) => {
                    handleOutlinePointerUp();
                    handleBoxEnd(event);
                  }}
                  ref={canvasRef}
                />
              </div>
            ) : mediaMode === "image" ? (
              <label className="upload-prompt">
                <input
                  accept="image/png,image/jpeg,image/webp"
                  onChange={handleFileChange}
                  type="file"
                />
                <span className="upload-icon" aria-hidden="true">
                  ↑
                </span>
                <strong>Choose an image to begin</strong>
                <span>PNG, JPG, or WebP · up to 15 MiB</span>
                <span className="upload-button">Browse files</span>
              </label>
            ) : videoUrl ? (
              <div className="media-layer">
                <video
                  className="source-image source-video"
                  onEnded={() => setIsVideoPlaying(false)}
                  onTimeUpdate={(event) => {
                    const time = event.currentTarget.currentTime;
                    const segmentEnd = videoSegmentStart + videoSegmentDuration;
                    if (time >= segmentEnd && !event.currentTarget.paused) {
                      event.currentTarget.pause();
                      event.currentTarget.currentTime = Math.max(
                        videoSegmentStart,
                        segmentEnd - 0.01,
                      );
                      setIsVideoPlaying(false);
                    }
                    const frameIndex = Math.min(
                      videoFrames.length - 1,
                      Math.round(
                        Math.max(0, time - videoSegmentStart) /
                          videoFrameInterval,
                      ),
                    );
                    if (frameIndex >= 0) setCurrentVideoFrame(frameIndex);
                  }}
                  ref={videoRef}
                  src={videoUrl}
                />
                <canvas
                  aria-label="Click to add video tracking prompts"
                  className={`prompt-canvas cursor-${tool}`}
                  onPointerDown={handleCanvasPointerDown}
                  onPointerMove={(event) => {
                    handleOutlinePointerMove(event);
                    handleBoxMove(event);
                  }}
                  onPointerUp={(event) => {
                    handleOutlinePointerUp();
                    handleBoxEnd(event);
                  }}
                  ref={canvasRef}
                />
              </div>
            ) : (
              <label className="upload-prompt">
                <input
                  accept="video/mp4,.mp4"
                  onChange={(event) => void handleVideoChange(event)}
                  type="file"
                />
                <span className="upload-icon" aria-hidden="true">
                  ▶
                </span>
                <strong>Choose a video to track</strong>
                  <span>
                    MP4 · track up to 15 seconds from any point · sampled at 2
                    frames/second
                  </span>
                  <span className="upload-button">Browse videos</span>
              </label>
            )}
          </div>

          {mediaMode === "video" && videoUrl && (
            <div className="video-segment-control">
              <label>
                Tracking segment starts at{" "}
                <strong>{selectedVideoSegmentStart.toFixed(1)}s</strong>
                {videoDuration !== null && (
                  <input
                    aria-label="Choose tracking segment start"
                    disabled={
                      isPreparingVideo ||
                      isRunning ||
                      videoDuration <= MAX_VIDEO_DURATION_SECONDS
                    }
                    max={Math.max(
                      0,
                      Math.floor(
                        (videoDuration - MAX_VIDEO_DURATION_SECONDS) * 2,
                      ) / 2,
                    )}
                    min={0}
                    onChange={(event) => {
                      const startTime = Number(event.currentTarget.value);
                      setSelectedVideoSegmentStart(startTime);
                      videoRef.current?.pause();
                      setIsVideoPlaying(false);
                      if (videoRef.current) {
                        videoRef.current.currentTime = startTime;
                      }
                    }}
                    step={0.5}
                    type="range"
                    value={selectedVideoSegmentStart}
                  />
                )}
              </label>
              <span>
                Active segment starts at {videoSegmentStart.toFixed(1)}s ·{" "}
                Tracking{" "}
                {Math.min(
                  MAX_VIDEO_DURATION_SECONDS,
                  videoDuration ?? 0,
                ).toFixed(1)}
                s of {(videoDuration ?? 0).toFixed(1)}s
              </span>
              {videoFile && videoDuration !== null &&
                videoDuration > MAX_VIDEO_DURATION_SECONDS && (
                  <button
                    className="secondary-button"
                    disabled={
                      isPreparingVideo ||
                      isRunning ||
                      selectedVideoSegmentStart === videoSegmentStart
                    }
                    onClick={() =>
                      void sampleVideoSegment(
                        videoFile,
                        selectedVideoSegmentStart,
                      )
                    }
                    type="button"
                  >
                    {isPreparingVideo ? "Sampling…" : "Apply tracking segment"}
                  </button>
                )}
            </div>
          )}

          {mediaMode === "video" && videoUrl && (
            <div className="video-controls">
              <button
                className="secondary-button"
                onClick={() => {
                  const player = videoRef.current;
                  if (!player) return;
                  if (player.paused) {
                    player.play()
                      .then(() => setIsVideoPlaying(true))
                      .catch((reason: unknown) =>
                        setError(
                          reason instanceof Error ? reason.message : String(reason),
                        ),
                      );
                  } else {
                    player.pause();
                    setIsVideoPlaying(false);
                  }
                }}
                type="button"
              >
                {isVideoPlaying ? "Pause" : "Play"}
              </button>
              <input
                aria-label="Seek video frame"
                disabled={!videoFrames.length}
                max={Math.max(0, videoFrames.length - 1)}
                min={0}
                onChange={(event) => {
                  const frameIndex = Number(event.currentTarget.value);
                  setCurrentVideoFrame(frameIndex);
                  if (videoRef.current) {
                    videoRef.current.currentTime =
                      videoSegmentStart + frameIndex * videoFrameInterval;
                  }
                }}
                step={1}
                type="range"
                value={currentVideoFrame}
              />
              <span>
                Frame {videoFrames.length ? currentVideoFrame + 1 : 0} /{" "}
                {videoFrames.length}
              </span>
            </div>
          )}

          {mediaMode === "image" && imageUrl && (
            <div className="image-footer">
              <div>
                <strong>{file?.name}</strong>
                {imageSize && (
                  <span>
                    {imageSize.width} × {imageSize.height}px
                  </span>
                )}
              </div>
              <label className="change-image">
                Change image
                <input
                  accept="image/png,image/jpeg,image/webp"
                  onChange={handleFileChange}
                  type="file"
                />
              </label>
            </div>
          )}
          {mediaMode === "video" && videoUrl && (
            <div className="image-footer">
              <div>
                <strong>{videoFile?.name}</strong>
                <span>
                  {videoFrames.length} tracking frames · frame {currentVideoFrame + 1}
                </span>
              </div>
              <span className="video-footnote">
                Add prompts for each object, then track them through the clip.
              </span>
            </div>
          )}
        </section>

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
                  onClick={() => void closePolygon()}
                  type="button"
                >
                  {isSavingOutline ? "Saving outline…" : "Score all parts"}
                </button>
                <div className="outline-secondary-actions">
                  <button
                    className="secondary-button"
                    disabled={(outline?.length ?? 0) < 3}
                    onClick={finishCurrentPart}
                    type="button"
                  >
                    Add another part
                  </button>
                  <button
                    className="secondary-button"
                    disabled={outlineParts.length === 0}
                    onClick={undoPart}
                    type="button"
                  >
                    Undo last part
                  </button>
                  <button
                    className="secondary-button"
                    onClick={clearOutline}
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
                    onClick={runSegmentation}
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
                      onClick={() => void acceptAnnotation()}
                      type="button"
                    >
                      {isSavingAnnotation ? "Saving…" : "Accept annotation"}
                    </button>
                  )}
                  {mediaMode === "image" && mask && (
                    <button
                      className="secondary-button"
                      onClick={downloadMask}
                      type="button"
                    >
                      Download PNG
                    </button>
                  )}
                  {mediaMode === "video" && Object.keys(videoMasks).length > 0 && (
                    <button
                      className="secondary-button"
                      onClick={downloadVideoMasks}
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
                    onClick={addTrackedObject}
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
                        onClick={() => {
                          setActiveTrackedObjectId(object.id);
                          focusTarget(object);
                          flashReferenceMask(object);
                          // A drawn outline belongs to one framing: after a zoom the
                          // pixels it covered are no longer what the annotator
                          // traced, so scoring it would measure the wrong shape.
                          setOutline(null);
                          setOutlineParts([]);
                          setOutlineResult(null);
                          if (mediaMode === "image") {
                            setMask(imageMasks[object.id] ?? null);
                          }
                        }}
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
                          // Seeded targets are fixed COCO annotations, so the row's
                          // action cannot be "remove the object"; it resets that
                          // target's work in the condition being annotated.
                          if (mediaMode === "video") {
                            removeTrackedObject(object.id);
                            return;
                          }
                          clearObjectWork(object.id);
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
                        onClick={() => setHighlightedPoint(index)}
                        role="button"
                        tabIndex={0}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            setHighlightedPoint(index);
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
                            // Stop the row's highlight handler: removing a point
                            // should not also change which row looks selected.
                            event.stopPropagation();
                            removeVideoPoint(index);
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
                          onClick={removeVideoBox}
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
                      onChange={(event) =>
                        setAnnotationId(event.currentTarget.value)
                      }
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
      </div>

      <footer className="page-footer">
        <span>Local inference · Images are processed on this machine</span>
        <span>
          Backend: {health?.model.device ?? "—"} ·{" "}
          {health?.model.config ?? "SAM2.1 Hiera-T"}
        </span>
      </footer>
      </div>
    </main>
  );
}

export default App;
