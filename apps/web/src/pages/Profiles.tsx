import { Fragment } from "react";

import { useProfiles } from "../api/hooks";

// Readable trait names, from docs/data-dictionary.md.
const TRAIT_LABELS: Record<string, string> = {
  age: "Age",
  gender: "Gender",
  education: "Education",
  country: "Country",
  nscore: "Neuroticism",
  escore: "Extraversion",
  oscore: "Openness",
  ascore: "Agreeableness",
  cscore: "Conscientiousness",
  impulsive: "Impulsiveness",
  ss: "Sensation seeking",
};

export default function Profiles() {
  const { data, isPending, isError, error } = useProfiles();

  if (isPending) return <p className="status">Loading profiles…</p>;
  if (isError) {
    return <p className="status">Couldn't load profiles: {error.message}</p>;
  }

  const { substances, distances, labels } = data;
  const maxDistance = Math.max(...distances.flat());

  return (
    <section>
      <div className="card">
        <h2>Do substances have distinct predictor profiles?</h2>
        <p className="caption">
          A profile is how often the decision trees split on each trait. Different
          substances were {data.averageBetween.toFixed(2)} apart on average, while
          the same substance under two tree settings was{" "}
          {data.averageWithin.toFixed(2)} apart. Substances differ only slightly
          more from each other than from themselves, so this is limited evidence
          for distinct profiles.
        </p>
      </div>

      <div className="card">
        <h2>Profile distance between substances</h2>
        <p className="caption">
          Brighter cells mean more similar profiles (smaller Manhattan distance).
          Hover over a cell for the exact value.
        </p>
        <div className="heatmap-wrap">
          <div
            className="heatmap"
            style={{
              gridTemplateColumns: `9rem repeat(${substances.length}, 1fr)`,
            }}
          >
            <div />
            {substances.map((s) => (
              <div key={s} className="heatmap-col">
                {labels[s]}
              </div>
            ))}
            {substances.map((row, i) => (
              <Fragment key={row}>
                <div className="heatmap-row">{labels[row]}</div>
                {distances[i].map((d, j) => {
                  const self = i === j;
                  const similarity = self
                    ? 0
                    : Math.round((1 - d / maxDistance) * 100);
                  return (
                    <div
                      key={substances[j]}
                      className="heatmap-cell"
                      title={
                        self
                          ? labels[row]
                          : `${labels[row]} and ${labels[substances[j]]}: ${d.toFixed(2)}`
                      }
                      style={{
                        background: `color-mix(in srgb, var(--color-primary) ${similarity}%, var(--color-card))`,
                        color:
                          similarity > 55
                            ? "var(--color-background)"
                            : "var(--color-text)",
                      }}
                    >
                      {self ? "" : d.toFixed(2)}
                    </div>
                  );
                })}
              </Fragment>
            ))}
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Most similar pairs</h2>
        <ul className="pairs">
          {data.mostSimilarPairs.map((pair) => {
            const [a, b] = pair.substances;
            const traits = Object.keys(pair.sharedTraits)
              .map((t) => TRAIT_LABELS[t] ?? t)
              .join(", ");
            return (
              <li key={`a-{b}`}>
                <strong>
                  {labels[a]} and {labels[b]}
                </strong>{" "}
                ({pair.distance.toFixed(2)}): both rely on {traits}
              </li>
            );
          })}
        </ul>
        <p className="caption">
          These pairs fall within the drug groups Fehrman et al. (2017) found, but
          their distances are within the variation caused by tree settings alone.
        </p>
      </div>

      <p className="caption">
        Not compared, because their trees didn't beat the baseline:{" "}
        {data.excluded.map((s) => labels[s] ?? s).join(", ")}. Profiles show which
        traits the models used, not causes of substance use.
      </p>
    </section>
  );
}