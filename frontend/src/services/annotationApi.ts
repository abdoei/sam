import type {
  CocoImage,
  HealthResponse,
  SavedAnnotation,
  SegmentResponse,
  VideoTrackResponse,
} from "../types/annotation";
import type { SaveAnnotationPayload, SavePolygonPayload } from "../types/api";
import type { ResultsResponse } from "../ResultsPage";
import { HttpClient, httpClient } from "./apiClient";

function assertSegmentResponse(body: unknown): SegmentResponse {
  if (!body || typeof body !== "object" || !("mask_png_base64" in body)) {
    throw new Error("The backend response did not contain a mask.");
  }
  return body as SegmentResponse;
}

function assertTrackResponse(body: unknown, expectedFrames: number, expectedObjects: number): VideoTrackResponse {
  if (!body || typeof body !== "object" || !("mask_png_base64" in body)) {
    throw new Error("The video tracker returned an incomplete mask sequence.");
  }
  const response = body as VideoTrackResponse;
  const masks = response.mask_png_base64;
  if (
    Object.keys(masks).length !== expectedObjects ||
    Object.values(masks).some((frames) => frames.length !== expectedFrames)
  ) {
    throw new Error("The video tracker returned an incomplete mask sequence.");
  }
  return response;
}

function assertSavedAnnotation(body: unknown, missingMessage: string): SavedAnnotation {
  if (!body || typeof body !== "object" || !("iou" in body) || !("dice" in body)) {
    throw new Error(missingMessage);
  }
  return body as SavedAnnotation;
}

/** API boundary for the annotation backend. Depends on HttpClient abstraction (DIP). */
export class AnnotationApi {
  private readonly http: HttpClient;

  constructor(http: HttpClient) {
    this.http = http;
  }

  getHealth(): Promise<HealthResponse> {
    return this.http.getJson<HealthResponse>("/api/health");
  }

  getCocoImages(): Promise<{ images: CocoImage[] }> {
    return this.http.getJson<{ images: CocoImage[] }>("/api/coco/images");
  }

  async getCocoImageFile(imageId: number, fileName: string): Promise<File> {
    const { blob } = await this.http.getBlob(`/api/coco/images/${imageId}`);
    return new File([blob], fileName, { type: blob.type || "image/jpeg" });
  }

  async getCocoMaskBase64(imageId: number, annotationId: number): Promise<string | null> {
    const buffer = await this.http.getArrayBuffer(`/api/coco/images/${imageId}/masks/${annotationId}`);
    if (!buffer) return null;
    let binary = "";
    const bytes = new Uint8Array(buffer);
    for (let index = 0; index < bytes.length; index += 1) {
      binary += String.fromCharCode(bytes[index]);
    }
    return btoa(binary);
  }

  async segment(form: FormData): Promise<SegmentResponse> {
    const body = await this.http.postForm<unknown>("/api/segment", form);
    return assertSegmentResponse(body);
  }

  async trackVideo(form: FormData, expectedFrames: number, expectedObjects: number): Promise<VideoTrackResponse> {
    const body = await this.http.postForm<unknown>("/api/video/track", form);
    return assertTrackResponse(body, expectedFrames, expectedObjects);
  }

  async saveAnnotation(payload: SaveAnnotationPayload): Promise<SavedAnnotation> {
    const body = await this.http.postJson<unknown, SaveAnnotationPayload>("/api/annotations", payload);
    return assertSavedAnnotation(body, "The backend response did not contain evaluation metrics.");
  }

  async savePolygonAnnotation(payload: SavePolygonPayload): Promise<SavedAnnotation> {
    const body = await this.http.postJson<unknown, SavePolygonPayload>("/api/annotations/polygon", payload);
    return assertSavedAnnotation(body, "The backend response did not contain evaluation metrics.");
  }

  getResults(): Promise<ResultsResponse> {
    return this.http.getJson<ResultsResponse>("/api/results");
  }

  exportResults(): Promise<{ blob: Blob; response: Response }> {
    return this.http.getBlob("/api/export");
  }
}

export const annotationApi = new AnnotationApi(httpClient);
