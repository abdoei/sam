export type MediaMode = "image" | "video";
export type Approach = "sam2" | "outline";

export type VisibleLayers = {
  prompts: boolean;
  draftBox: boolean;
  rings: boolean;
  masks: boolean;
  promptChips: boolean;
  outline: boolean;
};

export function visibleLayers(mediaMode: MediaMode, approach: Approach): VisibleLayers;
