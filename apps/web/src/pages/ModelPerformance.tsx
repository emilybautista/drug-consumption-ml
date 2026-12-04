import { useState } from "react";
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { useMetrics } from "../api/hooks";
import { colors } from "../theme";

const pct = (value: number) => `${(value * 100).toFixed(1)}%`;

export default function ModelPerformance() {
  const { data, isPending, isError, error } = useMetrics();
  const [selected, setSelected] = useState("cannabis");
  const [selectedModel, setSelectedModel] = useState<string | null>(null);

  if (isPending) return <p className="status">Loading model results…</p>;
  if (isError) {
    return <p className="status">Couldn't load model results: {error.message}</p>;
  }

  const substance =
    data.substances.find((s) => s.substance === selected) ?? data.substances[0];
  const baseline = substance.cvBaselineError;
  const models = [...substance.models].sort((a, b) => a.cvError - b.cvError);
  const chartRows = [
    ...models.map((m) => ({
      name: m.model,
      error: m.cvError,
      kind: m.cvError < baseline ? "beats" : "misses",
    })),
    { name: "Baseline: always guess most common", error: baseline, kind: "baseline" },
  ].sort((a, b) => a.error - b.error);

  const barColor = (kind: string) =>
    kind === "baseline"
      ? colors.accent
      : kind === "beats"
        ? colors.primary
        : colors.textMuted;

  // Confusion matrix: defaults to the model with the lowest CV error
  const matrixModel = models.find((m) => m.model === selectedModel) ?? models[0];
  const { cvTp: tp, cvFn: fn, cvTn: tn, cvFp: fp } = matrixModel;
  const total = tp + fn + tn + fp;

  return (
    <section>
      <label className="field">
        Substance
        <select
          value={substance.substance}
          onChange={(event) => setSelected(event.target.value)}
        >
          {data.substances.map((s) => (
            <option key={s.substance} value={s.substance}>
              {s.label}
            </option>
          ))}
        </select>
      </label>

      {substance.lowSupport && (
        <p className="note">
          Very few respondents fall in one group for {substance.label}, so these
          scores are unstable. Interpret with caution.
        </p>
      )}

      <div className="card">
        <h2>Cross-validation error for {substance.label}</h2>
        <p className="caption">
          Shorter is better. Blue bars beat the gold line: always guessing the most
          common answer ({pct(baseline)} error).
        </p>
        <ResponsiveContainer width="100%" height={360}>
          <BarChart data={chartRows} layout="vertical" margin={{ left: 8, right: 24 }}>
            <XAxis type="number" tickFormatter={pct} stroke={colors.textMuted} />
            <YAxis
              type="category"
              dataKey="name"
              width={230}
              stroke={colors.textMuted}
            />
            <Tooltip
              formatter={(value) => pct(Number(value))}
              contentStyle={{ background: colors.background, border: "none" }}
            />
            <Bar dataKey="error" name="error">
              {chartRows.map((row) => (
                <Cell key={row.name} fill={barColor(row.kind)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="card">
        <h2>Sensitivity and specificity</h2>
        <p className="caption">
          Sensitivity: share of actual users predicted correctly. Specificity: the
          same for non-users.
        </p>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>CV error</th>
              <th>Sensitivity</th>
              <th>Specificity</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model}>
                <td>{m.model}</td>
                <td>{pct(m.cvError)}</td>
                <td>{pct(m.cvSensitivity)}</td>
                <td>{pct(m.cvSpecificity)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <h2>Actual vs. predicted for {substance.label}</h2>
        <p className="caption">
          Confusion matrix from cross-validation: each of the {total.toLocaleString()}{" "}
          respondents is predicted by a model that never saw them.
        </p>
        <label className="field">
          Model
          <select
            value={matrixModel.model}
            onChange={(event) => setSelectedModel(event.target.value)}
          >
            {models.map((m) => (
              <option key={m.model} value={m.model}>
                {m.model}
              </option>
            ))}
          </select>
        </label>
        <table>
          <thead>
            <tr>
              <th></th>
              <th>Predicted non-user</th>
              <th>Predicted user</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Actual non-user</th>
              <td>{tn.toLocaleString()} (correct)</td>
              <td>{fp.toLocaleString()} (false alarm)</td>
            </tr>
            <tr>
              <th scope="row">Actual user</th>
              <td>{fn.toLocaleString()} (missed)</td>
              <td>{tp.toLocaleString()} (correct)</td>
            </tr>
          </tbody>
        </table>
        <p className="caption">
          Sensitivity = {tp.toLocaleString()} / {(tp + fn).toLocaleString()} ={" "}
          {pct(matrixModel.cvSensitivity)}. Specificity = {tn.toLocaleString()} /{" "}
          {(tn + fp).toLocaleString()} = {pct(matrixModel.cvSpecificity)}.
        </p>
      </div>

      <p className="caption">
        Shorter is better. Blue bars beat the gold baseline, which always guesses the
        most common answer ({pct(baseline)} error). Gray bars don't.
      </p>
    </section>
  );
}
