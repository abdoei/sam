import { useEffect } from "react";
import type { RefObject } from "react";
import { compositeMaskPixels } from "../maskOverlay.mjs";
import {
  BOX_SCREEN_WIDTH,
  OUTLINE_SCREEN_WIDTH,
  POINT_OUTLINE_SCREEN_WIDTH,
  POINT_SCREEN_RADIUS,
  REFERENCE_MASK_COLOR,
} from "../constants/annotation";
import type {
  BoxPrompt,
  ImageSize,
  OutlineRing,
  PointPrompt,
  SegmentResponse,
  Tool,
  TrackedObject,
  VideoFramePrompts,
  Viewport,
} from "../types/annotation";

type VisibleLayers = {
  prompts: boolean;
  draftBox: boolean;
  rings: boolean;
  masks: boolean;
};

type Params = {
  canvasRef: RefObject<HTMLCanvasElement | null>;
  imageSize: ImageSize | null;
  viewport: Viewport | null;
  mediaMode: "image" | "video";
  layers: VisibleLayers;
  tool: Tool;
  draftBox: BoxPrompt | null;
  trackedObjects: TrackedObject[];
  activeTrackedObjectId: number;
  imagePrompts: Record<number, VideoFramePrompts>;
  imageMasks: Record<number, SegmentResponse>;
  videoPrompts: Record<number, Record<number, VideoFramePrompts>>;
  videoMasks: Record<string, Array<string | null>>;
  currentVideoFrame: number;
  outline: OutlineRing | null;
  outlineParts: OutlineRing[];
  highlightedPoint: number | null;
  referenceMaskBase64: string | null;
  showReferenceMask: boolean;
  onError: (message: string) => void;
};

export function useCanvasRenderer({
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
  onError,
}: Params) {
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageSize) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    let active = true;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (viewport) {
      context.setTransform(1, 0, 0, 1, -viewport.x, -viewport.y);
    }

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
      if (layers.prompts) {
        if (mediaMode === "video") {
          // Only show prompts for the selected object to avoid mixing prompts
          // from different objects on the canvas.
          const object = trackedObjects.find((entry) => entry.id === activeTrackedObjectId);
          if (object) {
            const prompt = videoPrompts[object.id]?.[currentVideoFrame];
            if (prompt) {
              if (prompt.box) drawBox(prompt.box, object.color);
              drawPoints(prompt.points, object.color);
            }
          }
        } else {
          const object = trackedObjects.find((entry) => entry.id === activeTrackedObjectId);
          if (object) {
            const prompt = imagePrompts[object.id];
            if (prompt) {
              if (prompt.box) drawBox(prompt.box, object.color);
              drawPoints(prompt.points, object.color);
            }
          }
        }
      }
      if (layers.draftBox && draftBox) drawBox(draftBox, "#fbbf24");

      const ringsToDraw = !layers.rings
        ? []
        : outline && outline.length
          ? [...outlineParts, outline]
          : outlineParts;
      if (ringsToDraw.length) {
        ringsToDraw.forEach((ring, ringIndex) => {
          context.beginPath();
          context.moveTo(ring[0].x, ring[0].y);
          for (const point of ring.slice(1)) context.lineTo(point.x, point.y);
          const isCurrent = ringIndex === ringsToDraw.length - 1 && !!outline?.length;
          if (!isCurrent || tool === "freehand" || ring.length >= 3) {
            context.closePath();
            context.fillStyle = "rgba(34, 211, 238, 0.22)";
            context.fill();
          }
          context.strokeStyle = "#22d3ee";
          context.lineWidth = OUTLINE_SCREEN_WIDTH * pixelScale;
          context.stroke();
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

    const masks = !layers.masks
      ? []
      : (() => {
          // Only show the generated mask for the selected object to avoid mixing
          // masks from different objects on the canvas.
          const object = trackedObjects.find((entry) => entry.id === activeTrackedObjectId);
          if (!object) return [];
          if (mediaMode === "video") {
            const encoded = videoMasks[object.id]?.[currentVideoFrame];
            return encoded ? [{ encoded, color: object.color }] : [];
          }
          const result = imageMasks[object.id];
          return result ? [{ encoded: result.mask_png_base64, color: object.color }] : [];
        })();

    if (showReferenceMask && referenceMaskBase64) {
      masks.unshift({ encoded: referenceMaskBase64, color: REFERENCE_MASK_COLOR });
    }

    void Promise.all(
      masks.map(
        ({ encoded, color }) =>
          new Promise<{ image: HTMLImageElement; color: string }>((resolve, reject) => {
            const image = new Image();
            image.onload = () => resolve({ image, color });
            image.onerror = reject;
            image.src = `data:image/png;base64,${encoded}`;
          }),
      ),
    )
      .then((loadedMasks) => {
        if (!active) return;
        const composite = context.createImageData(imageSize.width, imageSize.height);
        loadedMasks.forEach(({ image, color }) => {
          const source = document.createElement("canvas");
          source.width = imageSize.width;
          source.height = imageSize.height;
          const sourceContext = source.getContext("2d");
          if (!sourceContext) return;
          sourceContext.drawImage(image, 0, 0, imageSize.width, imageSize.height);
          const pixels = sourceContext.getImageData(0, 0, imageSize.width, imageSize.height);
          compositeMaskPixels(composite.data, pixels.data, color);
        });
        if (viewport) {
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
          onError(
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
    activeTrackedObjectId,
    canvasRef,
    currentVideoFrame,
    draftBox,
    highlightedPoint,
    imageMasks,
    imagePrompts,
    imageSize,
    layers,
    mediaMode,
    onError,
    outline,
    outlineParts,
    referenceMaskBase64,
    showReferenceMask,
    tool,
    trackedObjects,
    videoMasks,
    videoPrompts,
    viewport,
  ]);
}
