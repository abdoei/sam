import type { Dispatch, SetStateAction } from "react";
import type { BoxPrompt, SegmentResponse, VideoFramePrompts } from "../types/annotation";

type Params = {
  mediaMode: "image" | "video";
  activeTrackedObjectId: number;
  currentVideoFrame: number;
  setVideoPrompts: Dispatch<SetStateAction<Record<number, Record<number, VideoFramePrompts>>>>;
  setImagePrompts: Dispatch<SetStateAction<Record<number, VideoFramePrompts>>>;
  setImageMasks: Dispatch<SetStateAction<Record<number, SegmentResponse>>>;
  setVideoMasks: Dispatch<SetStateAction<Record<string, Array<string | null>>>>;
  setMask: Dispatch<SetStateAction<SegmentResponse | null>>;
  setError: Dispatch<SetStateAction<string | null>>;
};

export function usePromptEditing({
  mediaMode,
  activeTrackedObjectId,
  currentVideoFrame,
  setVideoPrompts,
  setImagePrompts,
  setImageMasks,
  setVideoMasks,
  setMask,
  setError,
}: Params) {
  function addImagePoint(coordinate: { x: number; y: number }, label: 0 | 1) {
    setImagePrompts((current) => {
      const prompt = current[activeTrackedObjectId] ?? { points: [], box: null };
      return {
        ...current,
        [activeTrackedObjectId]: {
          ...prompt,
          points: [...prompt.points, { ...coordinate, label }],
        },
      };
    });
    setImageMasks({});
    setMask(null);
    setError(null);
  }

  function addVideoPoint(coordinate: { x: number; y: number }, label: 0 | 1) {
    setVideoPrompts((current) => {
      const prompt = current[activeTrackedObjectId]?.[currentVideoFrame] ?? { points: [], box: null };
      return {
        ...current,
        [activeTrackedObjectId]: {
          ...current[activeTrackedObjectId],
          [currentVideoFrame]: {
            ...prompt,
            points: [...prompt.points, { ...coordinate, label }],
          },
        },
      };
    });
    setVideoMasks({});
    setError(null);
  }

  function setImageBox(nextBox: BoxPrompt) {
    setImagePrompts((current) => ({
      ...current,
      [activeTrackedObjectId]: {
        ...(current[activeTrackedObjectId] ?? { points: [], box: null }),
        box: nextBox,
      },
    }));
    setImageMasks({});
    setMask(null);
    setError(null);
  }

  function setVideoBox(nextBox: BoxPrompt) {
    setVideoPrompts((current) => ({
      ...current,
      [activeTrackedObjectId]: {
        ...current[activeTrackedObjectId],
        [currentVideoFrame]: {
          ...(current[activeTrackedObjectId]?.[currentVideoFrame] ?? { points: [], box: null }),
          box: nextBox,
        },
      },
    }));
    setVideoMasks({});
    setError(null);
  }

  function removeVideoPoint(pointIndex: number) {
    if (mediaMode === "image") {
      setImagePrompts((current) => {
        const prompt = current[activeTrackedObjectId];
        if (!prompt) return current;
        const points = prompt.points.filter((_, index) => index !== pointIndex);
        const nextPrompts = { ...current };
        if (!points.length && !prompt.box) delete nextPrompts[activeTrackedObjectId];
        else nextPrompts[activeTrackedObjectId] = { ...prompt, points };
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
      if (!points.length && !nextFramePrompts.box) delete nextObjectPrompts[currentVideoFrame];
      else nextObjectPrompts[currentVideoFrame] = nextFramePrompts;
      return { ...current, [activeTrackedObjectId]: nextObjectPrompts };
    });
    setVideoMasks({});
  }

  function removeVideoBox() {
    if (mediaMode === "image") {
      setImagePrompts((current) => {
        const prompt = current[activeTrackedObjectId];
        if (!prompt) return current;
        const nextPrompts = { ...current };
        if (!prompt.points.length) delete nextPrompts[activeTrackedObjectId];
        else nextPrompts[activeTrackedObjectId] = { ...prompt, box: null };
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
      if (!framePrompts.points.length) delete nextObjectPrompts[currentVideoFrame];
      else nextObjectPrompts[currentVideoFrame] = { ...framePrompts, box: null };
      return { ...current, [activeTrackedObjectId]: nextObjectPrompts };
    });
    setVideoMasks({});
  }

  return { addImagePoint, addVideoPoint, setImageBox, setVideoBox, removeVideoPoint, removeVideoBox };
}
