/**
 * Which annotation layers belong on the canvas.
 *
 * The tool scores two conditions against the same ground truth: SAM2 prompting and a
 * manual outline. Their marks used to be drawn at the same time, so a click could
 * land among the other condition's points and the manual trace sat on top of the
 * model's own mask. One condition is visible at a time; switching back restores the
 * other one's work untouched.
 */

export type MediaMode = "image" | "video";
export type Approach = "sam2" | "outline";

export type VisibleLayers = {
  /** Point and box prompts. */
  prompts: boolean;
  /** The rectangle being dragged right now. */
  draftBox: boolean;
  /** Outline rings, both kept parts and the one in progress. */
  rings: boolean;
  /** SAM2 masks, which are the prompting condition's result. */
  masks: boolean;
  /** The per-prompt list under the object rows. */
  promptChips: boolean;
  /** Annotation controls that belong to the outline condition. */
  outline: boolean;
};

export function visibleLayers(mediaMode: MediaMode, approach: Approach): VisibleLayers {
  // Video tracking has no manual-outline condition, so it always shows prompts.
  const outline = mediaMode === "image" && approach === "outline";
  return {
    prompts: !outline,
    draftBox: !outline,
    rings: outline,
    masks: !outline,
    promptChips: !outline,
    outline,
  };
}
