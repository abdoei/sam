import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { PromptSidebar } from "../src/components/PromptSidebar";
import { makeTrackedObject, renderWithAnnotate } from "./helpers/annotateFixtures";

describe("PromptSidebar", () => {
  it("runs segmentation and accepts an image annotation", () => {
    const { actions } = renderWithAnnotate(<PromptSidebar />, {
      state: {
        mediaMode: "image",
        annotationApproach: "sam2",
        canRun: true,
        mask: { mask_png_base64: "abc", score: 0.91 } as never,
        annotationSeconds: null,
        activeObjectPrompts: { points: [{ x: 1, y: 2, label: 1 }], box: null },
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Generate mask" }));
    fireEvent.click(screen.getByRole("button", { name: "Accept annotation" }));

    expect(actions.onRunSegmentation).toHaveBeenCalledTimes(1);
    expect(actions.onAcceptAnnotation).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/0.910/)).toBeInTheDocument();
  });

  it("manages tracked objects and point actions", () => {
    const objects = [
      makeTrackedObject({ id: 1, name: "Object 1" }),
      makeTrackedObject({ id: 2, name: "Object 2", color: "#f97316" }),
    ];
    const { actions } = renderWithAnnotate(<PromptSidebar />, {
      state: {
        trackedObjects: objects,
        activeTrackedObjectId: 1,
        activeTarget: objects[0],
        activeObjectPrompts: {
          points: [
            { x: 10, y: 20, label: 1 },
            { x: 30, y: 40, label: 0 },
          ],
          box: null,
        },
        imagePrompts: {
          1: { points: [{ x: 10, y: 20, label: 1 }, { x: 30, y: 40, label: 0 }], box: null },
        },
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "+ Add object" }));
    fireEvent.click(screen.getByRole("button", { name: /^Object 2/ }));
    fireEvent.click(screen.getAllByRole("button", { name: /Remove .* point/ })[0]);

    expect(actions.onAddTrackedObject).toHaveBeenCalledTimes(1);
    expect(actions.onSelectObject).toHaveBeenCalledWith(objects[1]);
    expect(actions.onRemoveVideoPoint).toHaveBeenCalledWith(0);
  });

  it("shows outline controls and routes outline actions", () => {
    const { actions } = renderWithAnnotate(<PromptSidebar />, {
      state: {
        annotationApproach: "outline",
        tool: "polygon",
        layers: { prompts: false, draftBox: false, rings: true, masks: false, promptChips: false, outline: true },
        outline: [{ x: 1, y: 1 }, { x: 2, y: 1 }, { x: 2, y: 2 }],
        outlineParts: [[{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 0, y: 1 }]],
        outlineResult: { iou: 0.8, dice: 0.88 } as never,
        activeTarget: makeTrackedObject({ id: 1, annId: 99 }),
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Score all parts" }));
    fireEvent.click(screen.getByRole("button", { name: "Add another part" }));
    fireEvent.click(screen.getByRole("button", { name: "Undo last part" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear outline" }));

    expect(actions.onClosePolygon).toHaveBeenCalledTimes(1);
    expect(actions.onFinishCurrentPart).toHaveBeenCalledTimes(1);
    expect(actions.onUndoPart).toHaveBeenCalledTimes(1);
    expect(actions.onClearOutline).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/IoU/)).toBeInTheDocument();
  });
});
