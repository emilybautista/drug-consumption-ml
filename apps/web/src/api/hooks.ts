import { useQuery } from "@tanstack/react-query";

import { fetchMetrics, fetchProfiles } from "./client";

export function useMetrics() {
  return useQuery({ queryKey: ["metrics"], queryFn: fetchMetrics });
}

export function useProfiles() {
  return useQuery({ queryKey: ["profiles"], queryFn: fetchProfiles });
}