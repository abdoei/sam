import { useRef, useState } from "react";
import type { PointerEvent, RefObject } from "react";
import type { BoxPrompt, ImageSize, MediaMode, Tool, Viewport } from "../types/annotation";

type Params = {
  canvasRef: RefObject<HTMLCanvasElement | null>;
  imageSize: ImageSize | null;
  viewport: Viewport | null;
  mediaMode: MediaMode;
  tool: Tool;
  videoRef: RefObject<HTMLVideoElement | null>;
  onPauseVideo: () => void;
  onStartAnnotation: () => void;
  onVideoBox: (box: BoxPrompt) => void;
  onImageBox: (box: BoxPrompt) => void;
};

export function useBoxInteraction({
  canvasRef,
  imageSize,
  viewport,
  mediaMode,
  tool,
  videoRef,
  onPauseVideo,
  onStartAnnotation,
  onVideoBox,
  onImageBox,
}: Params) {
  const [draftBox, setDraftBox] = useState<BoxPrompt | null>(null);
  const boxStart = useRef<{ x: number; y: number } | null>(null);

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

  function handleBoxStart(event: PointerEvent<HTMLCanvasElement>) {
    if (tool !== "box") return;
    const coordinate = imageCoordinates(event);
    if (!coordinate) return;
    if (mediaMode === "video") {
      videoRef.current?.pause();
      onPauseVideo();
    }
    onStartAnnotation();
    boxStart.current = coordinate;
    setDraftBox({ x0: coordinate.x, y0: coordinate.y, x1: coordinate.x, y1: coordinate.y });
    event.currentTarget.setPointerCapture(event.pointerId);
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
      onVideoBox(nextBox);
      return;
    }
    onImageBox(nextBox);
  }

  function resetBox() {
    boxStart.current = null;
    setDraftBox(null);
  }

  return { draftBox, imageCoordinates, handleBoxStart, handleBoxMove, handleBoxEnd, resetBox };
}
