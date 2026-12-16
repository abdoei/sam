import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const getCocoImageFile = vi.fn();

vi.mock("../src/services/annotationApi", () => ({
  annotationApi: {
    getCocoImageFile: (...args: unknown[]) => getCocoImageFile(...args),
  },
}));

import { useMediaSelection } from "../src/hooks/useMediaSelection";

function makeTimer() {
  return { start: vi.fn(), reset: vi.fn(), elapsedSeconds: vi.fn(() => null) };
}

function makeParams(overrides: Record<string, unknown> = {}) {
  return {
    cocoImages: [
      { id: 10, file_name: "a.jpg", annotations: [{ id: 101, category_name: "person", category_id: 1 }] },
      { id: 20, file_name: "b.jpg", annotations: [] },
    ],
    isLoadingCocoImage: false,
    jumpImageId: "",
    selectedCocoImageIndex: 0,
    timer: makeTimer(),
    resetBox: vi.fn(),
    setActiveTrackedObjectId: vi.fn(),
    setAnnotationId: vi.fn(),
    setAnnotationSeconds: vi.fn(),
    setDatasetError: vi.fn(),
    setError: vi.fn(),
    setFile: vi.fn(),
    setImageMasks: vi.fn(),
    setImagePrompts: vi.fn(),
    setImageSize: vi.fn(),
    setImageUrl: vi.fn(),
    setInferenceMs: vi.fn(),
    setInferenceRuns: vi.fn(),
    setIsLoadingCocoImage: vi.fn(),
    setJumpImageId: vi.fn(),
    setMask: vi.fn(),
    setSavedAnnotation: vi.fn(),
    setSelectedCocoImageId: vi.fn(),
    setTotalInferenceMs: vi.fn(),
    setTrackedObjects: vi.fn(),
    setVideoMasks: vi.fn(),
    setVideoPrompts: vi.fn(),
    setViewport: vi.fn(),
    ...overrides,
  } as Parameters<typeof useMediaSelection>[0];
}

describe("useMediaSelection", () => {
  beforeEach(() => {
    getCocoImageFile.mockReset();
    vi.stubGlobal("URL", { createObjectURL: vi.fn(() => "blob:local"), revokeObjectURL: vi.fn() });
  });

  it("resets image state when a local file is selected", () => {
    const params = makeParams();
    const { result } = renderHook(() => useMediaSelection(params));

    const file = new File(["x"], "pic.png", { type: "image/png" });
    act(() => {
      result.current.handleFileChange({ currentTarget: { files: [file] } } as never);
    });

    expect(params.setFile).toHaveBeenCalledWith(file);
    expect(params.setSelectedCocoImageId).toHaveBeenCalledWith(null);
    expect(params.setTrackedObjects).toHaveBeenCalledWith([expect.objectContaining({ id: 1, name: "Object 1" })]);
    expect(params.setImagePrompts).toHaveBeenCalledWith({});
    expect(params.setVideoPrompts).toHaveBeenCalledWith({});
    expect(params.resetBox).toHaveBeenCalled();
    expect((params.timer as ReturnType<typeof makeTimer>).reset).toHaveBeenCalled();
  });

  it("loads a COCO image and seeds tracked objects", async () => {
    const file = new File(["img"], "a.jpg", { type: "image/jpeg" });
    getCocoImageFile.mockResolvedValue(file);
    const params = makeParams();
    const { result } = renderHook(() => useMediaSelection(params));

    await act(async () => {
      await result.current.loadCocoImage(10);
    });

    expect(getCocoImageFile).toHaveBeenCalledWith(10, "a.jpg");
    expect(params.setSelectedCocoImageId).toHaveBeenCalledWith(10);
    expect(params.setTrackedObjects).toHaveBeenCalledWith([
      expect.objectContaining({ annId: 101, name: "person #1" }),
    ]);
    expect(params.setAnnotationId).toHaveBeenCalledWith("101");
    expect(params.setIsLoadingCocoImage).toHaveBeenNthCalledWith(1, true);
    expect(params.setIsLoadingCocoImage).toHaveBeenLastCalledWith(false);
  });

  it("reports COCO load errors and clears loading state", async () => {
    getCocoImageFile.mockRejectedValue(new Error("nope"));
    const params = makeParams();
    const { result } = renderHook(() => useMediaSelection(params));

    await act(async () => {
      await result.current.loadCocoImage(10);
    });

    expect(params.setDatasetError).toHaveBeenCalledWith("nope");
    expect(params.setIsLoadingCocoImage).toHaveBeenLastCalledWith(false);
  });

  it("navigates to adjacent COCO sample", async () => {
    const file = new File(["img"], "b.jpg", { type: "image/jpeg" });
    getCocoImageFile.mockResolvedValue(file);
    const params = makeParams();
    const { result } = renderHook(() => useMediaSelection(params));

    act(() => {
      result.current.navigateCocoSample(1);
    });

    // loadCocoImage is async; wait microtask
    await act(async () => {});
    expect(getCocoImageFile).toHaveBeenCalledWith(20, "b.jpg");
  });

  it("validates jump-to-id input", async () => {
    getCocoImageFile.mockResolvedValue(new File(["img"], "b.jpg"));
    const params = makeParams({ jumpImageId: "bad" });
    const { result, rerender } = renderHook((p: Parameters<typeof useMediaSelection>[0]) => useMediaSelection(p), { initialProps: params });

    const preventDefault = vi.fn();
    act(() => {
      result.current.jumpToImageId({ preventDefault } as never);
    });
    expect(params.setError).toHaveBeenCalledWith(expect.stringContaining("not an image id"));

    const params2 = makeParams({ jumpImageId: "999" });
    rerender(params2);
    act(() => {
      result.current.jumpToImageId({ preventDefault } as never);
    });
    expect(params2.setError).toHaveBeenCalledWith("Image 999 is not in the COCO subset.");

    const params3 = makeParams({ jumpImageId: "20" });
    rerender(params3);
    act(() => {
      result.current.jumpToImageId({ preventDefault } as never);
    });
    await act(async () => {});
    expect(params3.setJumpImageId).toHaveBeenCalledWith("");
    expect(getCocoImageFile).toHaveBeenCalledWith(20, "b.jpg");
  });
});
