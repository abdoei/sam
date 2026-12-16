import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useSavedResultsRestore } from "../src/hooks/useSavedResultsRestore";
import type { TrackedObject } from "../src/types/annotation";

const baseObjects: TrackedObject[] = [
  { id: 1, name: "person #1", color: "#22c55e", annId: 101 },
  { id: 2, name: "car #2", color: "#38bdf8", annId: 102 },
];

describe("useSavedResultsRestore", () => {
  it("marks objects done from saved SAM2 and polygon results", () => {
    const setTrackedObjects = vi.fn();
    const results = {
      image_id: null,
      methods: [
        {
          method: "sam2",
          all_count: 1,
          results: [{ ann_id: 101, image_id: 10, category_name: "person", iou: 0.91, dice: 0.95, elapsed_seconds: 1 }],
        },
        {
          method: "polygon",
          all_count: 1,
          results: [{ ann_id: 102, image_id: 10, category_name: "car", iou: 0.8, dice: 0.88, elapsed_seconds: 2 }],
        },
      ],
      totals: { scope: { count: 2 }, all: { count: 2 } },
      errors: [],
    };

    renderHook(() =>
      useSavedResultsRestore({
        mediaMode: "image",
        results: results as never,
        selectedCocoImageId: 10,
        setTrackedObjects: setTrackedObjects as never,
      }),
    );

    expect(setTrackedObjects).toHaveBeenCalledTimes(1);
    const updater = setTrackedObjects.mock.calls[0][0] as (current: TrackedObject[]) => TrackedObject[];
    const next = updater(baseObjects);

    expect(next[0]).toMatchObject({ samDone: true, samIou: 0.91, outlineDone: false, outlineIou: undefined });
    expect(next[1]).toMatchObject({ samDone: false, samIou: undefined, outlineDone: true, outlineIou: 0.8 });
  });

  it("does nothing when no image is selected or mode is not image", () => {
    const setTrackedObjects = vi.fn();
    const { rerender } = renderHook(
      ({ mediaMode, selectedCocoImageId }) =>
        useSavedResultsRestore({
          mediaMode,
          results: { methods: [] } as never,
          selectedCocoImageId,
          setTrackedObjects: setTrackedObjects as never,
        }),
      { initialProps: { mediaMode: "video" as const, selectedCocoImageId: 10 as number | null } },
    );

    expect(setTrackedObjects).not.toHaveBeenCalled();

    rerender({ mediaMode: "image", selectedCocoImageId: null });
    expect(setTrackedObjects).not.toHaveBeenCalled();
  });

  it("returns same object reference when completion state is unchanged", () => {
    const setTrackedObjects = vi.fn();
    const results = {
      methods: [
        { method: "sam2", results: [{ ann_id: 101, image_id: 10, iou: 0.5 }] },
      ],
    };
    const objects: TrackedObject[] = [
      { id: 1, name: "person #1", color: "#22c55e", annId: 101, samDone: true, samIou: 0.5, outlineDone: false, outlineIou: undefined },
    ];

    renderHook(() =>
      useSavedResultsRestore({
        mediaMode: "image",
        results: results as never,
        selectedCocoImageId: 10,
        setTrackedObjects: setTrackedObjects as never,
      }),
    );

    const updater = setTrackedObjects.mock.calls[0][0] as (current: TrackedObject[]) => TrackedObject[];
    const next = updater(objects);
    expect(next[0]).toBe(objects[0]);
  });
});
