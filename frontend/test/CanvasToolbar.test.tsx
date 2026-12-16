import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CanvasToolbar } from "../src/components/CanvasToolbar";
import { renderWithAnnotate } from "./helpers/annotateFixtures";

describe("CanvasToolbar", () => {
  it("switches mode, approach, and tool through actions", () => {
    const { actions } = renderWithAnnotate(<CanvasToolbar />, {
      state: { mediaMode: "image", annotationApproach: "sam2", tool: "positive" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Video" }));
    fireEvent.click(screen.getByRole("button", { name: "Manual outline" }));
    fireEvent.click(screen.getByRole("button", { name: "Draw a box" }));

    expect(actions.onSelectVideoMode).toHaveBeenCalledTimes(1);
    expect(actions.onSelectAnnotationApproach).toHaveBeenCalledWith("outline");
    expect(actions.onSelectTool).toHaveBeenCalledWith("box");
  });

  it("navigates and jumps to COCO samples", () => {
    const onJumpToImageId = vi.fn((event: { preventDefault: () => void }) => event.preventDefault());
    const { actions } = renderWithAnnotate(<CanvasToolbar />, {
      state: {
        cocoImages: [
          { id: 10, file_name: "a.jpg", annotations: [] } as never,
          { id: 20, file_name: "b.jpg", annotations: [] } as never,
        ],
        selectedCocoImageId: 10,
        selectedCocoImageIndex: 0,
        jumpImageId: "20",
      },
      actions: { onJumpToImageId },
    });

    fireEvent.click(screen.getByRole("button", { name: "Next COCO sample" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Choose a COCO validation image" }), {
      target: { value: "20" },
    });
    fireEvent.change(screen.getByLabelText("Jump to id"), { target: { value: "20" } });
    fireEvent.submit(screen.getByRole("button", { name: "Go" }).closest("form")!);

    expect(actions.onNavigateCocoSample).toHaveBeenCalledWith(1);
    expect(actions.onLoadCocoImage).toHaveBeenCalledWith(20);
    expect(onJumpToImageId).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Previous COCO sample" })).toBeDisabled();
  });

  it("shows canvas actions for the active image condition", () => {
    const { actions } = renderWithAnnotate(<CanvasToolbar />, {
      state: {
        mediaMode: "image",
        selectedCocoImageId: 42,
        showReferenceMask: false,
        viewport: { x: 0, y: 0, width: 10, height: 10 },
        imagePrompts: { 1: { points: [{ x: 1, y: 2, label: 1 }], box: null } },
        mask: { mask_png_base64: "abc", score: 0.9 } as never,
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Fit image" }));
    fireEvent.click(screen.getByRole("button", { name: "Show reference mask" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear prompts" }));

    expect(actions.onFitImage).toHaveBeenCalledTimes(1);
    expect(actions.onToggleReferenceMask).toHaveBeenCalledTimes(1);
    expect(actions.onClearActiveCondition).toHaveBeenCalledTimes(1);
  });

  it("uses outline clear state when outline layer is active", () => {
    renderWithAnnotate(<CanvasToolbar />, {
      state: {
        layers: { prompts: false, draftBox: false, rings: true, masks: false, promptChips: false, outline: true },
        outline: null,
        outlineParts: [],
        outlineResult: null,
      },
    });

    expect(screen.getByRole("button", { name: "Clear outline" })).toBeDisabled();
  });
});
