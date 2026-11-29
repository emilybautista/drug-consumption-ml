import { useMetrics } from "./api/hooks";

export default function App() {
  const { data, isPending, isError, error } = useMetrics();

  if (isPending) return <p>Loading…</p>;
  if (isError) return <p>Could not load metrics: {error.message}</p>;
  return <p>Loaded {data.substances.length} substances.</p>;
}


