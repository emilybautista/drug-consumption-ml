import type { components } from "./schema";

export type MetricsResponse = components["schemas"]["MetricsResponse"];
export type ProfilesResponse = components["schemas"]["ProfilesResponse"];

// Empty during development: Vite forwards /api to the local API.
const API_URL = import.meta.env.VITE_API_URL ?? "";

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_URL}${path}`);
  if (!response.ok) {
    throw new Error(`Request to ${path} failed with status ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export function fetchMetrics() {
  return getJson<MetricsResponse>("/api/metrics");
}

export function fetchProfiles() {
  return getJson<ProfilesResponse>("/api/profiles");
}