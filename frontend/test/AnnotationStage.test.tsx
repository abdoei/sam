import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AnnotationStage } from "../src/components/AnnotationStage";
import { renderWithAnnotate } from "./helpers/annotateFixtures";

describe("AnnotationStage", () => {
  it("shows image upload prompt and forwards file selection", () => {
    const { actions, container } = renderWithAnnotate(<AnnotationStage />, {
      state: { mediaMode: "image", imageUrl: null },
    });

    const input = container.querySelector('.upload-prompt input[type="file"]');
    expect(input).not.toBeNull();
    const file = new File(["x"], "a.png", { type: "image/png" });
    fireEvent.change(input as Element, { target: { files: [file] } });

    expect(actions.onFileChange).toHaveBeenCalledTimes(1);
  });

  it("renders image canvas and forwards pointer interactions", () => {
    const { actions } = renderWithAnnotate(<AnnotationStage />, {
      state: {
        mediaMode: "image",
        imageUrl: "blob:image",
        imageSize: { width: 100, height: 80 },
        tool: "positive",
        file: new File(["x"], "img.png", { type: "image/png" }),
      },
    });

    const canvas = screen.getByRole("img", { name: "Selected image for segmentation" }).parentElement?.querySelector("canvas") as HTMLCanvasElement;
    fireEvent.pointerDown(canvas, { clientX: 10, clientY: 20, button: 0 });
    fireEvent.pointerMove(canvas, { clientX: 12, clientY: 22 });
    fireEvent.pointerUp(canvas, { clientX: 12, clientY: 22 });

    expect(actions.onCanvasPointerDown).toHaveBeenCalledTimes(1);
    expect(actions.onCanvasPointerMove).toHaveBeenCalledTimes(1);
    expect(actions.onCanvasPointerUp).toHaveBeenCalledTimes(1);
    expect(screen.getByText("img.png")).toBeInTheDocument();
  });

  it("renders video controls and forwards playback actions", () => {
    const { actions } = renderWithAnnotate(<AnnotationStage />, {
      state: {
        mediaMode: "video",
        videoUrl: "blob:video",
        videoFile: new File(["v"], "clip.mp4", { type: "video/mp4" }),
        videoFrames: [new Blob(), new Blob(), new Blob()],
        currentVideoFrame: 1,
        isVideoPlaying: false,
        selectedVideoSegmentStart: 0,
        videoSegmentStart: 0,
        videoDuration: 5,
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Play" }));
    fireEvent.change(screen.getByRole("slider", { name: "Seek video frame" }), { target: { value: "2" } });

    expect(actions.onToggleVideoPlayback).toHaveBeenCalledTimes(1);
    expect(actions.onSeekFrame).toHaveBeenCalledWith(2);
    expect(screen.getByText(/Frame 2 \/ 3/)).toBeInTheDocument();
  });
});
