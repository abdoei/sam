import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
  type PointerEvent,
} from "react";
import { compositeMaskPixels } from "./maskOverlay.mjs";
import { visibleLayers } from "./canvasLayers.mts";
import { ResultsPage, type ResultsResponse, type ResultRow } from "./ResultsPage";
import { SavedMaskPreview } from "./SavedMaskPreview";
import { zoomViewportFor } from "./targetZoom.mjs";
import "./App.css";

type Tool = "positive" | "negative" | "box" | "polygon" | "freehand";

type PointPrompt = {
  x: number;
  y: number;
  label: 0 | 1;
};

type BoxPrompt = {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
};

type ImageSize = {
  width: number;
  height: number;
};

type Viewport = ImageSize & { x: number; y: number };

type HealthResponse = {
  status: string;
  model: {
    ready: boolean;
    installed: boolean;
    checkpoint_configured: boolean;
    config: string;
    device: string;
  };
};

type SegmentResponse = {
  width: number;
  height: number;
  score: number;
  mask_png_base64: string;
};

type CocoAnnotation = {
  id: number;
  category_id: number;
  category_name: string;
  area: number;
  label?: string;
  centroid?: { x: number; y: number } | null;
  bbox?: [number, number, number, number] | null;
};

type CocoImage = {
  id: number;
  file_name: string;
  width: number;
  height: number;
  annotations: CocoAnnotation[];
};

type SavedAnnotation = {
  saved: boolean;
  iou: number;
  dice: number;
  elapsed_seconds: number;
  manifest_path: string;
};

type VideoFramePrompts = {
  points: PointPrompt[];
  box: BoxPrompt | null;
};

type TrackedObject = {
  id: number;
  name: string;
  color: string;
  /** COCO annotation this object is scored against, when seeded from ground truth. */
  annId?: number;
  /** IoU from the accepted SAM2 annotation for this object. */
  samIou?: number;
  /** IoU from the scored manual outline annotation for this object. */
  outlineIou?: number;
  /** Whether this object has an accepted SAM2 annotation. */
  samDone?: boolean;
  /** Whether this object has a scored manual outline annotation. */
  outlineDone?: boolean;
};

type VideoTrackResponse = {
  width: number;
  height: number;
  frame_count: number;
  mask_png_base64: Record<string, Array<string | null>>;
};

const TRACK_OBJECT_COLORS = [
  "#22c55e",
  "#38bdf8",
  "#f59e0b",
  "#e879f9",
  "#fb7185",
  "#a3e635",
  "#818cf8",
  "#2dd4bf",
];
const INITIAL_TRACKED_OBJECT: TrackedObject = {
  id: 1,
  name: "Object 1",
  color: TRACK_OBJECT_COLORS[0],
};
const VIDEO_FRAME_INTERVAL_SECONDS = 0.5;
const MAX_VIDEO_DURATION_SECONDS = 15;
const MAX_VIDEO_FILE_BYTES = 100 * 1024 * 1024;
const MAX_VIDEO_FRAME_DIMENSION = 1280;

/** Prompt markers keep these sizes in on-screen pixels, at any zoom level. */
const POINT_SCREEN_RADIUS = 4;
const POINT_OUTLINE_SCREEN_WIDTH = 1;
const BOX_SCREEN_WIDTH = 2;

/** Reference ground-truth mask, drawn differently from SAM2's own masks. */
const REFERENCE_MASK_COLOR = "#22d3ee";

/** How long the reference mask stays visible after its row is selected. */
const REFERENCE_MASK_FLASH_MS = 2000;

/** Click within this many image pixels of the first vertex to close a polygon. */
const POLYGON_CLOSE_DISTANCE = 12;
/** Minimum pointer travel, in image pixels, between freehand samples. */
const FREEHAND_SAMPLE_DISTANCE = 2;
/** Outline stroke keeps this width in on-screen pixels, like the prompt chrome. */
const OUTLINE_SCREEN_WIDTH = 2;

function objectsFromAnnotations(annotations: CocoAnnotation[]): TrackedObject[] {
  return annotations.map((annotation, index) => ({
    id: index + 1,
    name: annotation.label ?? `${annotation.category_name} #${index + 1}`,
    color: TRACK_OBJECT_COLORS[index % TRACK_OBJECT_COLORS.length],
    annId: annotation.id,
  }));
}

function monotonicNow(): number {
  return performance.now();
}

const toolLabels: Record<Tool, string> = {
  positive: "Add object point",
  negative: "Add background point",
  box: "Draw a box",
  polygon: "Click vertices",
  freehand: "Trace outline",
};

/** Tools that draw the manual outline condition instead of prompting SAM2. */
const OUTLINE_TOOLS = new Set<Tool>(["polygon", "freehand"]);

/** The two annotation approaches, each with only the tools it needs. */
type AnnotationApproach = "sam2" | "outline";

const TOOLS_BY_APPROACH: Record<AnnotationApproach, Tool[]> = {
  sam2: ["positive", "negative", "box"],
  outline: ["polygon", "freehand"],
};

const TOOL_ICONS: Record<Tool, string> = {
  positive: "+",
  negative: "−",
  box: "□",
  polygon: "⬡",
  freehand: "✎",
};

function errorMessage(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (detail) return JSON.stringify(detail);
  return "The request failed. Check that the backend is running and try again.";
}

async function extractVideoFrames(
  file: File,
  startTime: number,
): Promise<{
  frames: Blob[];
  width: number;
  height: number;
  interval: number;
  duration: number;
  sourceDuration: number;
}> {
  if (file.size > MAX_VIDEO_FILE_BYTES) {
    throw new Error("Video mode supports MP4 files up to 100 MiB.");
  }
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.preload = "auto";
  video.muted = true;
  video.src = url;

  try {
    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error("Could not read the selected MP4 video."));
    });
    if (!Number.isFinite(video.duration) || video.duration <= 0) {
      throw new Error("The selected video has no readable duration.");
    }
    const scale = Math.min(
      1,
      MAX_VIDEO_FRAME_DIMENSION / video.videoWidth,
      MAX_VIDEO_FRAME_DIMENSION / video.videoHeight,
      Math.sqrt(921600 / (video.videoWidth * video.videoHeight)),
    );
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not create a canvas to sample video frames.");
    if (video.readyState < 2) {
      await new Promise<void>((resolve, reject) => {
        video.onloadeddata = () => resolve();
        video.onerror = () => reject(new Error("Could not decode the selected video."));
      });
    }

    const duration = Math.min(
      MAX_VIDEO_DURATION_SECONDS,
      video.duration - startTime,
    );
    const frameCount = Math.ceil(duration / VIDEO_FRAME_INTERVAL_SECONDS);
    const frames: Blob[] = [];
    for (let frameIndex = 0; frameIndex < frameCount; frameIndex += 1) {
      const frameTime = Math.min(
        startTime + frameIndex * VIDEO_FRAME_INTERVAL_SECONDS,
        Math.max(0, video.duration - 0.01),
      );
      if (Math.abs(video.currentTime - frameTime) > 0.001) {
        await new Promise<void>((resolve, reject) => {
          const cleanup = () => {
            clearTimeout(timeout);
            video.removeEventListener("seeked", onSeeked);
            video.removeEventListener("error", onError);
          };
          const onSeeked = () => {
            cleanup();
            resolve();
          };
          const onError = () => {
            cleanup();
            reject(new Error(`Could not decode video frame ${frameIndex}.`));
          };
          const timeout = window.setTimeout(() => {
            cleanup();
            reject(new Error(`Timed out while decoding video frame ${frameIndex}.`));
          }, 10000);
          video.addEventListener("seeked", onSeeked, { once: true });
          video.addEventListener("error", onError, { once: true });
          video.currentTime = frameTime;
        });
      }
      context.drawImage(video, 0, 0, width, height);
      const frame = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob(
          (blob) => (blob ? resolve(blob) : reject(new Error("Could not encode a sampled frame."))),
          "image/jpeg",
          0.82,
        );
      });
      frames.push(frame);
    }
    return {
      frames,
      width,
      height,
      interval: VIDEO_FRAME_INTERVAL_SECONDS,
      duration,
      sourceDuration: video.duration,
    };
  } finally {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [activePage, setActivePage] = useState<"annotate" | "results" | "about">(
    "annotate",
  );
  const [mediaMode, setMediaMode] = useState<"image" | "video">("image");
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
  const [outlineParts, setOutlineParts] = useState<{ x: number; y: number }[][]>([]);
  /** The ring currently being drawn, or null. */
  const [outline, setOutline] = useState<{ x: number; y: number }[] | null>(null);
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
  const activeImagePrompts = imagePrompts[activeTrackedObjectId] ?? {
    points: [],
    box: null,
  };
  const activeVideoFramePrompts =
    videoPrompts[activeTrackedObjectId]?.[currentVideoFrame] ?? {
      points: [],
      box: null,
    };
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
    fetch("/api/health")
      .then(async (response) => {
        if (!response.ok)
          throw new Error(`Backend health check failed (${response.status})`);
        return (await response.json()) as HealthResponse;
      })
      .then((result) => {
        if (active) {
          setHealth(result);
          setHealthError(null);
        }
      })
      .catch((reason: unknown) => {
        if (active) {
          setHealth(null);
          setHealthError(
            reason instanceof Error ? reason.message : String(reason),
          );
        }
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    fetch("/api/coco/images")
      .then(async (response) => {
        const body = await response.json();
        if (!response.ok) throw new Error(errorMessage(body.detail));
        return body as { images: CocoImage[] };
      })
      .then((result) => {
        if (active) {
          setCocoImages(result.images);
          setDatasetError(null);
        }
      })
      .catch((reason: unknown) => {
        if (active) {
          setCocoImages([]);
          setDatasetError(
            reason instanceof Error ? reason.message : String(reason),
          );
        }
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
        try {
          const response = await fetch(
            `/api/coco/images/${selectedCocoImageId}/masks/${annotation.id}`,
          );
          if (!response.ok) return null;
          const buffer = await response.arrayBuffer();
          let binary = "";
          const bytes = new Uint8Array(buffer);
          for (let index = 0; index < bytes.length; index += 1) {
            binary += String.fromCharCode(bytes[index]);
          }
          return [annotation.id, btoa(binary)] as const;
        } catch {
          return null;
        }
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

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageSize) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    let active = true;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
    // When zoomed, the buffer covers only the viewport; drawing continues in image
    // coordinates and this translation maps them onto the smaller buffer.
    if (viewport) {
      context.setTransform(1, 0, 0, 1, -viewport.x, -viewport.y);
    }
    // Prompts are sized in on-screen pixels so they stay small and crisp at any
    // zoom: drawing them in image pixels made them balloon and pixelate when the
    // view was magnified. The buffer may be smaller than the image, so convert.
    const visibleWidth = viewport?.width ?? imageSize.width;
    const visibleHeight = viewport?.height ?? imageSize.height;
    const pixelScale = Math.min(visibleWidth / canvas.width, visibleHeight / canvas.height) || 1;
    const pointRadius = POINT_SCREEN_RADIUS * pixelScale;
    const pointOutline = Math.max(1, POINT_OUTLINE_SCREEN_WIDTH * pixelScale);
    const drawBox = (selectedBox: BoxPrompt, color: string) => {
      context.strokeStyle = color;
      context.lineWidth = Math.max(1, BOX_SCREEN_WIDTH * pixelScale);
      context.strokeRect(
        selectedBox.x0,
        selectedBox.y0,
        selectedBox.x1 - selectedBox.x0,
        selectedBox.y1 - selectedBox.y0,
      );
    };
    const drawPoints = (promptPoints: PointPrompt[], positiveColor: string) => {
      promptPoints.forEach((point, index) => {
        // The selected point gets a ring so it can be picked out among many.
        const selected = highlightedPoint === index;
        if (selected) {
          context.beginPath();
          context.arc(point.x, point.y, pointRadius + pointOutline * 3, 0, Math.PI * 2);
          context.strokeStyle = "#fbbf24";
          context.lineWidth = pointOutline * 2;
          context.stroke();
        }
        context.beginPath();
        context.arc(point.x, point.y, pointRadius, 0, Math.PI * 2);
        context.fillStyle = point.label === 1 ? positiveColor : "#ef4444";
        context.fill();
        context.lineWidth = pointOutline;
        context.strokeStyle = "#ffffff";
        context.stroke();
      });
    };
    const drawPrompts = () => {
      if (!active) return;
      // One condition at a time on the canvas. Drawing the SAM2 points and the
      // manual outline together left two sets of marks over the object, and the
      // annotator could not tell which of them the next click belonged to.
      if (layers.prompts) {
        if (mediaMode === "video") {
          trackedObjects.forEach((object) => {
            const prompt = videoPrompts[object.id]?.[currentVideoFrame];
            if (!prompt) return;
            if (prompt.box) drawBox(prompt.box, object.color);
            drawPoints(prompt.points, object.color);
          });
        } else {
          trackedObjects.forEach((object) => {
            const prompt = imagePrompts[object.id];
            if (!prompt) return;
            if (prompt.box) drawBox(prompt.box, object.color);
            drawPoints(prompt.points, object.color);
          });
        }
      }
      if (layers.draftBox && draftBox) drawBox(draftBox, "#fbbf24");

      // Finished parts and the ring in progress: every piece of the object stays
      // visible so a second disconnected part adds to the first rather than
      // replacing it.
      const ringsToDraw = !layers.rings
        ? []
        : outline && outline.length
          ? [...outlineParts, outline]
          : outlineParts;
      if (ringsToDraw.length) {
        ringsToDraw.forEach((ring, ringIndex) => {
          context.beginPath();
          context.moveTo(ring[0].x, ring[0].y);
          for (const point of ring.slice(1)) {
            context.lineTo(point.x, point.y);
          }
          const isCurrent = ringIndex === ringsToDraw.length - 1 && !!outline?.length;
          if (!isCurrent || tool === "freehand" || ring.length >= 3) {
            context.closePath();
            context.fillStyle = "rgba(34, 211, 238, 0.22)";
            context.fill();
          }
          context.strokeStyle = "#22d3ee";
          context.lineWidth = OUTLINE_SCREEN_WIDTH * pixelScale;
          context.stroke();

          // Vertex handles only while placing a polygon, and small enough not to
          // hide the edge being drawn.
          if (tool === "polygon" && isCurrent) {
            ring.forEach((point, index) => {
              context.beginPath();
              context.arc(point.x, point.y, POINT_SCREEN_RADIUS * pixelScale, 0, Math.PI * 2);
              context.fillStyle = index === 0 ? "#fbbf24" : "#22d3ee";
              context.fill();
            });
          }
        });
      }
    };

    // The SAM2 masks are the prompting condition's result. Leaving them on screen
    // while the outline is traced would hand the model's own answer to the baseline
    // it is being compared against, so they belong to the prompting view only.
    const masks = !layers.masks
      ? []
      : mediaMode === "video"
        ? trackedObjects.flatMap((object) => {
            const encoded = videoMasks[object.id]?.[currentVideoFrame];
            return encoded ? [{ encoded, color: object.color }] : [];
          })
        : trackedObjects.flatMap((object) => {
            const result = imageMasks[object.id];
            return result
              ? [{ encoded: result.mask_png_base64, color: object.color }]
              : [];
          });

    // The reference mask draws beneath the predicted ones so a comparison is
    // possible without the prediction hiding what it is scored against.
    if (showReferenceMask && referenceMaskBase64) {
      masks.unshift({ encoded: referenceMaskBase64, color: REFERENCE_MASK_COLOR });
    }

    void Promise.all(
      masks.map(
        ({ encoded, color }) =>
          new Promise<{ image: HTMLImageElement; color: string }>(
            (resolve, reject) => {
              const image = new Image();
              image.onload = () => resolve({ image, color });
              image.onerror = reject;
              image.src = `data:image/png;base64,${encoded}`;
            },
          ),
      ),
    )
      .then((loadedMasks) => {
        if (!active) return;
        const composite = context.createImageData(
          imageSize.width,
          imageSize.height,
        );
        loadedMasks.forEach(({ image, color }) => {
          const source = document.createElement("canvas");
          source.width = imageSize.width;
          source.height = imageSize.height;
          const sourceContext = source.getContext("2d");
          if (!sourceContext) return;
          sourceContext.drawImage(image, 0, 0, imageSize.width, imageSize.height);
          const pixels = sourceContext.getImageData(
            0,
            0,
            imageSize.width,
            imageSize.height,
          );
          compositeMaskPixels(composite.data, pixels.data, color);
        });
        if (viewport) {
          // putImageData ignores the canvas transform, so copy the visible region
          // out of the full-size composite into the zoomed buffer.
          const buffer = document.createElement("canvas");
          buffer.width = imageSize.width;
          buffer.height = imageSize.height;
          buffer.getContext("2d")?.putImageData(composite, 0, 0);
          context.setTransform(1, 0, 0, 1, 0, 0);
          context.clearRect(0, 0, canvas.width, canvas.height);
          context.drawImage(
            buffer,
            viewport.x,
            viewport.y,
            viewport.width,
            viewport.height,
            0,
            0,
            canvas.width,
            canvas.height,
          );
          context.setTransform(1, 0, 0, 1, -viewport.x, -viewport.y);
        } else {
          context.putImageData(composite, 0, 0);
        }
        drawPrompts();
      })
      .catch((reason: unknown) => {
        if (active) {
          setError(
            reason instanceof Error
              ? `Could not draw the returned mask: ${reason.message}`
              : "Could not draw a returned mask.",
          );
        }
      });

    return () => {
      active = false;
    };
  }, [
    activeTarget,
    annotationApproach,
    layers,
    currentVideoFrame,
    draftBox,
    imageMasks,
    imagePrompts,
    imageSize,
    mediaMode,
    trackedObjects,
    videoMasks,
    videoPrompts,
    viewport,
    referenceMaskBase64,
    showReferenceMask,
    outline,
    outlineParts,
    tool,
    highlightedPoint,
  ]);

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
      const response = await fetch(`/api/coco/images/${imageId}`);
      if (!response.ok) {
        const body = await response.json();
        throw new Error(errorMessage(body.detail));
      }
      const blob = await response.blob();
      const nextFile = new File([blob], record.file_name, {
        type: blob.type || "image/jpeg",
      });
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
    fetch("/api/results")
      .then(async (response) => {
        if (!response.ok) throw new Error(`Results unavailable (${response.status})`);
        return (await response.json()) as ResultsResponse;
      })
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
      const response = await fetch("/api/export");
      if (!response.ok) {
        const body = (await response.json()) as { detail?: unknown };
        throw new Error(errorMessage(body.detail));
      }
      const blob = await response.blob();
      const disposition = response.headers.get("content-disposition") ?? "";
      const match = /filename="([^"]+)"/.exec(disposition);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = match?.[1] ?? "annotations.zip";
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (reason: unknown) {
      // The reason goes next to the button that was pressed. The annotate view's
      // banner is hidden while the results page is open, so routing it there made a
      // refused export look like a click that did nothing.
      setExportError(
        reason instanceof Error
          ? `Export failed: ${reason.message}`
          : "Export failed.",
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
      const response = await fetch("/api/annotations/polygon", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_id: selectedCocoImageId,
          annotation_id: activeTarget.annId,
          elapsed_seconds: elapsedSeconds,
          parts: rings.map((ring) => ring.map((point) => [point.x, point.y])),
          mode: tool === "freehand" ? "freehand" : "polygon",
        }),
      });
      const body = (await response.json()) as SavedAnnotation | { detail?: unknown };
      if (!response.ok) {
        throw new Error(errorMessage("detail" in body ? body.detail : null));
      }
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
    const id = Math.max(0, ...trackedObjects.map((object) => object.id)) + 1;
    const object: TrackedObject = {
      id,
      name: `Object ${id}`,
      color: TRACK_OBJECT_COLORS[(id - 1) % TRACK_OBJECT_COLORS.length],
    };
    setTrackedObjects((current) => [...current, object]);
    setActiveTrackedObjectId(id);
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
          const response = await fetch("/api/segment", {
            method: "POST",
            body: form,
          });
          const body = (await response.json()) as
            | SegmentResponse
            | { detail?: unknown };
          if (!response.ok) {
            throw new Error(errorMessage("detail" in body ? body.detail : null));
          }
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
      const response = await fetch("/api/video/track", {
        method: "POST",
        body: form,
      });
      const body = (await response.json()) as
        | VideoTrackResponse
        | { detail?: unknown };
      if (!response.ok) {
        throw new Error(errorMessage("detail" in body ? body.detail : null));
      }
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
        trackedObjects.find((object) => object.id === Number(objectId))?.name ??
        `Object-${objectId}`;
      objectMasks.forEach((encodedMask, frameIndex) => {
        if (!encodedMask) return;
        const link = document.createElement("a");
        link.href = `data:image/png;base64,${encodedMask}`;
        link.download = `${videoFile?.name.replace(/\.mp4$/i, "") ?? "video"}-${objectName.replace(/\s+/g, "-").toLowerCase()}-mask-${frameIndex.toString().padStart(5, "0")}.png`;
        link.click();
      });
    });
  }

  function downloadMask() {
    if (!mask) return;
    const link = document.createElement("a");
    link.href = `data:image/png;base64,${mask.mask_png_base64}`;
    const name =
      annotationId.trim() || file?.name.replace(/\.[^.]+$/, "") || "mask";
    link.download = `${name}-sam2-mask.png`;
    link.click();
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
        const response = await fetch("/api/annotations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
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
              box: prompts.box
                ? [
                    prompts.box.x0,
                    prompts.box.y0,
                    prompts.box.x1,
                    prompts.box.y1,
                  ]
                : null,
            },
          }),
        });
        const body = (await response.json()) as
          | SavedAnnotation
          | { detail?: unknown };
        if (!response.ok) {
          throw new Error(errorMessage("detail" in body ? body.detail : null));
        }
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
      Object.values(imagePrompts).some(
        (prompt) => prompt.points.length || prompt.box,
      ) &&
      !isRunning,
  );
  const modelStatus = healthError
    ? "API unavailable"
    : health?.model.ready
      ? "Model ready"
      : health
        ? "Checkpoint needed"
        : "Checking API";

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="SAM2 Annotator home">
          <span className="brand-mark">S</span>
          <span>
            SAM2 <strong>Annotator</strong>
          </span>
        </a>
        <nav className="topbar-nav" aria-label="Main navigation">
          {(["annotate", "results", "about"] as const).map((page) => (
            <button
              aria-current={activePage === page ? "page" : undefined}
              className={`nav-button ${activePage === page ? "selected" : ""}`}
              key={page}
              onClick={() => {
                if (page !== "annotate") {
                  videoRef.current?.pause();
                  setIsVideoPlaying(false);
                }
                setActivePage(page);
                if (page === "results") {
                  setResultsVersion((current) => current + 1);
                }
              }}
              type="button"
            >
              {page === "annotate"
                ? "Annotate"
                : page === "results"
                  ? "Results"
                  : "About"}
            </button>
          ))}
        </nav>
        <div
          className={`service-status ${health?.model.ready ? "is-ready" : ""}`}
        >
          <span className="status-dot" />
          {modelStatus}
        </div>
      </header>

      <section className="about-page" hidden={activePage !== "about"}>
          <div className="about-heading">
            <p className="eyebrow">ABOUT THIS PROJECT</p>
            <h1>Interactive segmentation, made local.</h1>
            <p className="subtitle">
              A two-person Digital Image Processing project exploring
              prompt-guided object annotation with SAM 2.1.
            </p>
          </div>

          <section className="card about-project">
            <p className="eyebrow">THE PROJECT</p>
            <h2>SAM2 Annotator</h2>
            <p>
              This application lets an annotator add multiple objects to a COCO
              image or video, give each object its own positive or negative
              points and rectangles, and inspect separate color-coded masks.
              Video mode propagates each prompted object through the sampled
              clip. A COCO reference mask stays hidden during prompting and is
              used only to calculate IoU and Dice after image annotation
              acceptance.
            </p>
            <div className="about-facts">
              <span><strong>Model</strong>SAM 2.1 Hiera-Tiny</span>
              <span><strong>Dataset</strong>COCO 2017 val2017 subset</span>
              <span><strong>Stack</strong>FastAPI · React · TypeScript</span>
            </div>
          </section>

          <section className="about-team" aria-labelledby="team-heading">
            <p className="eyebrow">THE TEAM</p>
            <h2 id="team-heading">Project contributors</h2>
            <div className="student-grid">
              <article className="card student-card">
                <span className="student-badge">A</span>
                <p className="eyebrow">STUDENT A · 2301498</p>
                <h3>Abdelhafeez Aref Abdelhafeez Almaz</h3>
                <p>COCO data preparation and manual-baseline work.</p>
              </article>
              <article className="card student-card">
                <span className="student-badge">B</span>
                <p className="eyebrow">STUDENT B · 2501925</p>
                <h3>Abdelrahman Eid Ashour Mohamed</h3>
                <p>SAM 2 integration, annotation tool, and evaluation workflow.</p>
              </article>
            </div>
          </section>
      </section>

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
                  // An explicit toggle cancels a pending flash so its result is what
                  // the annotator asked for, not what the flash timer had queued.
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
                  {toolLabels[nextTool]}
                </button>
              ))}
            </div>
            {mediaMode === "image" ? (
              <>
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
                  onChange={(event) => void handleVideoChange(event)}
                  type="file"
                />
              </label>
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
              {layers.outline
                ? "Clear outline"
                : "Clear prompts"}
            </button>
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
                    Polygon condition · IoU{" "}
                    <strong>{outlineResult.iou.toFixed(3)}</strong> · Dice{" "}
                    <strong>{outlineResult.dice.toFixed(3)}</strong>
                    <span>Saved to the polygon evaluation manifest.</span>
                  </p>
                )}
              </div>
            ) : (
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
              </div>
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

          <section className="card result-card">
            <div className="card-heading">
              <div>
                <p className="eyebrow">RESULT</p>
                <h2>
                  {mediaMode === "image" && annotationApproach === "outline"
                    ? "Current outline"
                    : "Current mask"}
                </h2>
              </div>
              {(mask || Object.keys(videoMasks).length > 0) && (
                <span className="result-tag">
                  {annotationApproach === "outline" ? "MANUAL" : "SAM2"}
                </span>
              )}
            </div>
            {mediaMode === "video" && Object.keys(videoMasks).length ? (
              <div className="result-summary">
                <p>
                  Tracked{" "}
                  <strong>{Object.keys(videoMasks).length} objects</strong>
                  {" · "}
                  <strong>
                    {Math.max(
                      0,
                      ...Object.values(videoMasks).map((masks) =>
                        masks.filter(Boolean).length,
                      ),
                    )}{" "}
                    frames each
                  </strong>
                </p>
                <button
                  className="secondary-button"
                  onClick={downloadVideoMasks}
                  type="button"
                >
                  Download mask frames
                </button>
              </div>
            ) : mediaMode === "image" && annotationApproach === "outline" ? (
              <>
                <div className="result-summary">
                  <p>
                    {outlineResult
                      ? "Manual outline scored against ground truth."
                      : "Draw and score an outline to record manual annotation."}
                  </p>
                </div>
                {outlineResult && (
                  <p className="evaluation-metrics">
                    Ground-truth comparison · IoU{" "}
                    <strong>{outlineResult.iou.toFixed(3)}</strong>
                    {" · "}Dice{" "}
                    <strong>{outlineResult.dice.toFixed(3)}</strong>
                    <span>Saved to the polygon evaluation manifest.</span>
                  </p>
                )}
                {annotationSeconds !== null && (
                  <p className="runtime-note">
                    Total annotation time: {annotationSeconds.toFixed(2)}s
                  </p>
                )}
              </>
            ) : mediaMode === "image" && mask ? (
              <>
                <div className="result-summary">
                  <p>
                    SAM2 confidence score{" "}
                    <strong>{mask.score.toFixed(3)}</strong>
                  </p>
                  <button
                    className="secondary-button"
                    onClick={downloadMask}
                    type="button"
                  >
                    Download PNG
                  </button>
                </div>
                {annotationSeconds !== null && (
                  <p className="runtime-note">
                    Total annotation time: {annotationSeconds.toFixed(2)}s (from
                    first prompt to acceptance)
                  </p>
                )}
                {savedAnnotation && (
                  <p className="evaluation-metrics">
                    Ground-truth comparison · IoU{" "}
                    <strong>{savedAnnotation.iou.toFixed(3)}</strong>
                    {" · "}Dice{" "}
                    <strong>{savedAnnotation.dice.toFixed(3)}</strong>
                    <span>Saved to the local evaluation manifest.</span>
                  </p>
                )}
              </>
            ) : (
              <p className="empty-result">
                {annotationApproach === "outline"
                  ? "Your outline score will appear here."
                  : "Your generated mask will appear over the image."}
              </p>
            )}
            {inferenceMs !== null && (
              <p className="runtime-note">
                Inference: <strong>{(totalInferenceMs / 1000).toFixed(2)}s total</strong>
                {inferenceRuns > 1 && (
                  <>
                    {" "}
                    across {inferenceRuns} generation trials (last{" "}
                    {(inferenceMs / 1000).toFixed(2)}s, mean{" "}
                    {(totalInferenceMs / 1000 / inferenceRuns).toFixed(2)}s)
                  </>
                )}
                {inferenceRuns === 1 && (
                  <> ({inferenceRuns} generation trial)</>
                )}{" "}
                — not total annotation time
              </p>
            )}
          </section>

          <section className="protocol-note">
            <span className="note-icon" aria-hidden="true">
              i
            </span>
            <p>
              <strong>Evaluation plan</strong>
              Compare per-instance mask IoU with COCO ground truth and measure
              total annotation time separately from inference latency. The timer
              starts at the first prompt and stops when you accept the mask.
            </p>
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
