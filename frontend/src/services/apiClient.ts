import { errorMessage } from "../utils/errors";

/**
 * Encapsulates HTTP transport concerns (request/response parsing, errors).
 * Other services depend on this abstraction instead of calling fetch directly.
 */
export class HttpClient {
  private readonly baseUrl: string;

  constructor(baseUrl = "") {
    this.baseUrl = baseUrl;
  }

  private async parseJson<T>(response: Response): Promise<T> {
    return (await response.json()) as T;
  }

  private async assertOk(response: Response): Promise<void> {
    if (response.ok) return;
    let detail: unknown = null;
    try {
      const body = (await response.json()) as { detail?: unknown };
      detail = body.detail;
    } catch {
      // ignore parse failures; fall back below
    }
    throw new Error(errorMessage(detail ?? `Request failed (${response.status}).`));
  }

  async getJson<T>(path: string): Promise<T> {
    const response = await fetch(`${this.baseUrl}${path}`);
    await this.assertOk(response);
    return this.parseJson<T>(response);
  }

  async postJson<TResponse, TBody = unknown>(path: string, body: TBody): Promise<TResponse> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    await this.assertOk(response);
    return this.parseJson<TResponse>(response);
  }

  async postForm<T>(path: string, form: FormData): Promise<T> {
    const response = await fetch(`${this.baseUrl}${path}`, { method: "POST", body: form });
    await this.assertOk(response);
    return this.parseJson<T>(response);
  }

  async getBlob(path: string): Promise<{ blob: Blob; response: Response }> {
    const response = await fetch(`${this.baseUrl}${path}`);
    await this.assertOk(response);
    return { blob: await response.blob(), response };
  }

  async getArrayBuffer(path: string): Promise<ArrayBuffer | null> {
    const response = await fetch(`${this.baseUrl}${path}`);
    if (!response.ok) return null;
    return response.arrayBuffer();
  }
}

export const httpClient = new HttpClient();
