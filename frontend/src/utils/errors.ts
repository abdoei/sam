export function errorMessage(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (detail) return JSON.stringify(detail);
  return "The request failed. Check that the backend is running and try again.";
}
