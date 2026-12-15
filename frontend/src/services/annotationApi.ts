import type {
  CocoImage,
  HealthResponse,
  SavedAnnotation,
  SegmentResponse,
  VideoTrackResponse,
} from "../types/annotation";
import type { ResultsResponse } from "../ResultsPage";
import { HttpClient, httpClient } from "./apiClient";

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

  segment(form: FormData): Promise<SegmentResponse | { detail?: unknown }> {
    return this.http.postForm<SegmentResponse | { detail?: unknown }>("/api/segment", form);
  }

  trackVideo(form: FormData): Promise<VideoTrackResponse | { detail?: unknown }> {
    return this.http.postForm<VideoTrackResponse | { detail?: unknown }>("/api/video/track", form);
  }

  saveAnnotation(payload: unknown): Promise<SavedAnnotation | { detail?: unknown }> {
    return this.http.postJson<SavedAnnotation | { detail?: unknown }>("/api/annotations", payload);
  }

  savePolygonAnnotation(payload: unknown): Promise<SavedAnnotation | { detail?: unknown }> {
    return this.http.postJson<SavedAnnotation | { detail?: unknown }>("/api/annotations/polygon", payload);
  }

  getResults(): Promise<ResultsResponse> {
    return this.http.getJson<ResultsResponse>("/api/results");
  }

  exportResults(): Promise<{ blob: Blob; response: Response }> {
    return this.http.getBlob("/api/export");
  }
}

export const annotationApi = new AnnotationApi(httpClient);
