import { AlertTriangle, Bell, CheckCircle2, FlaskConical, Waves } from "lucide-react";
import { useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge, Button, Card, CardTitle, StatTile } from "../components/ui";
import { api, type SimulateDriftResponse } from "../lib/api";

export function Monitoring() {
  const [intensity, setIntensity] = useState(3);
  const [data, setData] = useState<SimulateDriftResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setLoading(true);
    setError(null);
    try {
      setData(await api.simulateDrift(intensity));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  const pvalues =
    data?.features.map((f) => ({
      name: f.name,
      p: f.p_value,
      drifted: f.drifted,
    })) ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Data Drift &amp; Monitoring</h1>
          <p className="text-sm text-slate-400">
            Evidently-style K-S drift detection with automated retraining alerts.
          </p>
        </div>
        <div className="flex items-center gap-4">
          <label className="flex items-center gap-2 text-xs text-slate-400">
            intensity
            <input
              type="range"
              min={0}
              max={10}
              step={1}
              value={intensity}
              onChange={(e) => setIntensity(Number(e.target.value))}
              className="accent-indigo-500"
            />
            <span className="w-4 tabular-nums text-slate-200">{intensity}</span>
          </label>
          <Button onClick={run} disabled={loading}>
            <FlaskConical size={16} />
            {loading ? "Simulating…" : "Simulate Data Drift"}
          </Button>
        </div>
      </div>

      {error ? (
        <div className="flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-300">
          <AlertTriangle size={16} />
          {error}
        </div>
      ) : null}

      {data ? (
        <>
          {/* Retrain alert */}
          {data.decision.should_retrain ? (
            <div className="flex items-start gap-3 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-red-200">
              <Bell size={18} className="mt-0.5" />
              <div>
                <div className="font-semibold">Retraining triggered</div>
                <div className="text-sm text-red-300/90">{data.decision.reasons.join("; ")}</div>
              </div>
            </div>
          ) : (
            <div className="flex items-center gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-emerald-200">
              <CheckCircle2 size={18} />
              <div className="text-sm">Drift within thresholds — no retraining needed.</div>
            </div>
          )}

          <div className="grid gap-4 sm:grid-cols-3">
            <StatTile
              label="Dataset drift"
              value={data.drift.dataset_drift ? "DETECTED" : "STABLE"}
              accent={data.drift.dataset_drift ? "text-red-400" : "text-emerald-400"}
            />
            <StatTile
              label="Drift share"
              value={`${Math.round(data.drift.dataset_drift_share * 100)}%`}
              hint={`${data.drift.drifted_features_count} / ${data.drift.n_features} features`}
              accent="text-amber-400"
            />
            <StatTile
              label="Drifted features"
              value={data.drift.drifted_features.length}
              hint={data.drift.drifted_features.join(", ") || "none"}
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            {/* p-values */}
            <Card>
              <CardTitle
                title="Feature Drift (K-S p-values)"
                subtitle="Bars below the 0.05 line have drifted"
                icon={<Waves size={16} />}
              />
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={pvalues} margin={{ bottom: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="name"
                    stroke="#64748b"
                    fontSize={10}
                    angle={-35}
                    textAnchor="end"
                    interval={0}
                  />
                  <YAxis domain={[0, 1]} stroke="#64748b" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      background: "#0f172a",
                      border: "1px solid #1e293b",
                      borderRadius: 8,
                      color: "#e2e8f0",
                    }}
                    formatter={(v: number) => [v.toFixed(4), "p-value"]}
                  />
                  <ReferenceLine y={0.05} stroke="#f87171" strokeDasharray="4 4" />
                  <Bar dataKey="p" radius={[4, 4, 0, 0]}>
                    {pvalues.map((d) => (
                      <Cell key={d.name} fill={d.drifted ? "#f87171" : "#34d399"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </Card>

            {/* Distribution shift */}
            <Card>
              <CardTitle
                title="Amount Distribution Shift"
                subtitle="Reference vs current batch"
                icon={<Waves size={16} />}
              />
              <ResponsiveContainer width="100%" height={260}>
                <AreaChart data={data.distributions.amount}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="bin" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      background: "#0f172a",
                      border: "1px solid #1e293b",
                      borderRadius: 8,
                      color: "#e2e8f0",
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="reference"
                    stroke="#818cf8"
                    fill="#818cf8"
                    fillOpacity={0.3}
                    isAnimationActive={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="current"
                    stroke="#fbbf24"
                    fill="#fbbf24"
                    fillOpacity={0.3}
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
              <div className="mt-2 flex gap-4 text-xs text-slate-400">
                <span className="flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full bg-indigo-400" /> reference
                </span>
                <span className="flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full bg-amber-400" /> current
                </span>
              </div>
            </Card>
          </div>

          {/* Feature table */}
          <Card>
            <CardTitle title="Per-feature Drift Detail" />
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="text-xs uppercase tracking-wide text-slate-500">
                  <tr className="border-b border-slate-800">
                    <th className="py-2 pr-4">Feature</th>
                    <th className="py-2 pr-4">p-value</th>
                    <th className="py-2 pr-4">Reference mean</th>
                    <th className="py-2 pr-4">Current mean</th>
                    <th className="py-2">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {data.features.map((f) => (
                    <tr key={f.name} className="border-b border-slate-900/70">
                      <td className="py-2 pr-4 font-mono text-xs text-slate-300">{f.name}</td>
                      <td className="py-2 pr-4 tabular-nums">{f.p_value.toFixed(4)}</td>
                      <td className="py-2 pr-4 tabular-nums text-slate-400">{f.reference_mean}</td>
                      <td className="py-2 pr-4 tabular-nums text-slate-400">{f.current_mean}</td>
                      <td className="py-2">
                        {f.drifted ? <Badge tone="red">drifted</Badge> : <Badge tone="green">stable</Badge>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      ) : (
        <Card>
          <div className="flex h-48 flex-col items-center justify-center gap-2 text-slate-500">
            <Waves size={28} />
            <p className="text-sm">Run a simulation to visualize drift metrics.</p>
          </div>
        </Card>
      )}
    </div>
  );
}
