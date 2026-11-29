import { useState } from "react";
import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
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

  if (isPending) return <p className="status">Loading model results…</p>;
  if (isError) {
    return <p className="status">Couldn't load model results: {error.message}</p>;
  }

  const substance =
    data.substances.find((s) => s.substance === selected) ?? data.substances[0];
  const baseline = substance.cvBaselineError;
  const models = [...substance.models].sort((a, b) => a.cvError - b.cvError);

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
          <BarChart data={models} layout="vertical" margin={{ top: 20, left: 8, right: 24 }}>
            <XAxis type="number" tickFormatter={pct} stroke={colors.textMuted} />
            <YAxis
              type="category"
              dataKey="model"
              width={230}
              stroke={colors.textMuted}
            />
            <Tooltip
              formatter={(value) => pct(Number(value))}
              contentStyle={{ background: colors.background, border: "none" }}
            />
            <Bar dataKey="cvError" name="CV error">
              {models.map((m) => (
                <Cell
                  key={m.model}
                  fill={m.cvError < baseline ? colors.primary : colors.textMuted}
                />
              ))}
            </Bar>
            <ReferenceLine x={baseline} stroke={colors.accent} strokeWidth={2} ifOverflow="extendDomain" label={{ value: "Baseline", position: "top", fill: colors.accent }}/>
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

      <p className="caption">
        Self-reported survey data. These scores describe this sample only, not the
        general population.
      </p>
    </section>
  );
}