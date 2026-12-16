import { useRef, useState } from "react";
import { FREEHAND_SAMPLE_DISTANCE, POLYGON_CLOSE_DISTANCE } from "../constants/annotation";
import { annotationApi } from "../services/annotationApi";
import type { OutlineRing, SavedAnnotation, Tool, TrackedObject } from "../types/annotation";
import { monotonicNow } from "../utils/time";

type Params = {
  selectedCocoImageId: number | null;
  activeTarget?: TrackedObject;
  activeTrackedObjectId: number;
  tool: Tool;
  annotationStart: { current: number | null };
  onRefreshResults: () => void;
  onError: (message: string | null) => void;
  onSetAnnotationSeconds: (seconds: number | null) => void;
  onMarkOutlineDone: (objectId: number, iou: number) => void;
};

export function useOutlineEditor({
  selectedCocoImageId,
  activeTarget,
  activeTrackedObjectId,
  tool,
  annotationStart,
  onRefreshResults,
  onError,
  onSetAnnotationSeconds,
  onMarkOutlineDone,
}: Params) {
  const [outlineParts, setOutlineParts] = useState<OutlineRing[]>([]);
  const [outline, setOutline] = useState<OutlineRing | null>(null);
  const drawingOutline = useRef(false);
  const [outlineResult, setOutlineResult] = useState<SavedAnnotation | null>(null);
  const [isSavingOutline, setIsSavingOutline] = useState(false);

  function clearOutlineDrawing() {
    setOutlineParts([]);
    setOutline(null);
    setOutlineResult(null);
  }

  function resetOutlineState() {
    clearOutlineDrawing();
    onError(null);
    annotationStart.current = null;
    onSetAnnotationSeconds(null);
  }

  function startPolygonPoint(point: { x: number; y: number }) {
    setOutlineResult(null);
    onError(null);
    setOutline((current) => {
      const points = current ?? [];
      if (points.length >= 3) {
        const first = points[0];
        if (Math.hypot(first.x - point.x, first.y - point.y) <= POLYGON_CLOSE_DISTANCE) {
          return points;
        }
      }
      return [...points, point];
    });
  }

  function startFreehand(point: { x: number; y: number }) {
    drawingOutline.current = true;
    setOutline([point]);
    setOutlineResult(null);
  }

  function moveFreehand(point: { x: number; y: number }) {
    if (tool !== "freehand" || !drawingOutline.current) return;
    setOutline((current) => {
      if (!current?.length) return current;
      const last = current[current.length - 1];
      if (Math.hypot(last.x - point.x, last.y - point.y) < FREEHAND_SAMPLE_DISTANCE) return current;
      return [...current, point];
    });
  }

  function endFreehand() {
    if (tool !== "freehand" || !drawingOutline.current) return;
    drawingOutline.current = false;
    setOutline((current) => {
      if (current && current.length >= 3) {
        setOutlineParts((parts) => [...parts, current]);
      }
      return null;
    });
  }

  function outlineRings(): OutlineRing[] {
    const rings = [...outlineParts];
    if (outline && outline.length >= 3) rings.push(outline);
    return rings;
  }

  async function submitOutline(rings: OutlineRing[]) {
    if (!rings.length) return;
    if (selectedCocoImageId === null || activeTarget?.annId === undefined) {
      onError("Select a COCO object row before scoring an outline.");
      return;
    }
    if (annotationStart.current === null) return;
    const elapsedSeconds = (monotonicNow() - annotationStart.current) / 1000;
    setIsSavingOutline(true);
    onError(null);
    try {
      const body = await annotationApi.savePolygonAnnotation({
        image_id: selectedCocoImageId,
        annotation_id: activeTarget.annId,
        elapsed_seconds: elapsedSeconds,
        parts: rings.map((ring) => ring.map((point) => [point.x, point.y] as [number, number])),
        mode: tool === "freehand" ? "freehand" : "polygon",
      });
      setOutlineResult(body);
      onRefreshResults();
      onSetAnnotationSeconds(elapsedSeconds);
      onMarkOutlineDone(activeTrackedObjectId, body.iou);
      annotationStart.current = null;
    } catch (reason: unknown) {
      onError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsSavingOutline(false);
    }
  }

  function closePolygon() {
    const rings = outlineRings();
    if (!rings.length) {
      onError("Draw at least one part before scoring.");
      return;
    }
    void submitOutline(rings);
  }

  function finishCurrentPart() {
    if (!outline || outline.length < 3) {
      onError("A part needs at least three points.");
      return;
    }
    setOutlineParts((parts) => [...parts, outline]);
    setOutline(null);
    onError(null);
  }

  function undoPart() {
    setOutlineParts((parts) => parts.slice(0, -1));
  }

  return {
    outlineParts,
    outline,
    outlineResult,
    isSavingOutline,
    setOutlineParts,
    setOutline,
    setOutlineResult,
    clearOutlineDrawing,
    resetOutlineState,
    startPolygonPoint,
    startFreehand,
    moveFreehand,
    endFreehand,
    closePolygon,
    finishCurrentPart,
    undoPart,
  };
}
