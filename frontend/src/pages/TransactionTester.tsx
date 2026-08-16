import { AlertTriangle, Dices, Send, Timer } from "lucide-react";
import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { RiskGauge } from "../components/RiskGauge";
import { Badge, Button, Card, CardTitle, StatTile } from "../components/ui";
import { api, type PredictRequest, type PredictResponse } from "../lib/api";
import { randomTransaction } from "../lib/sample";
import { formatMs, MERCHANT_CATEGORIES } from "../lib/utils";

const EMPTY: PredictRequest = {
  user_id: "user_00042",
  amount: 4200,
  merchant_category: "money_transfer",
  review_text: "unauthorized charge, disputing",
  txn_count_30d: 12,
  avg_amount_30d: 130,
};

export function TransactionTester() {
  const [form, setForm] = useState<PredictRequest>(EMPTY);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function update<K extends keyof PredictRequest>(key: K, value: PredictRequest[K]) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  async function submit() {
    setLoading(true);
    setError(null);
    try {
      setResult(await api.predict(form));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  const latencyData = result
    ? [
        { stage: "Feature Store", ms: result.latency.feature_ms, fill: "#818cf8" },
        { stage: "ONNX Scorer", ms: result.latency.inference_ms, fill: "#34d399" },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Live Transaction Tester</h1>
        <p className="text-sm text-slate-400">
          Score a single transaction in real time against the ONNX model.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Form */}
        <Card>
          <CardTitle title="Transaction" subtitle="Fill the fields or randomize" icon={<Send size={16} />} />
          <div className="grid grid-cols-2 gap-4">
            <Field label="User ID">
              <input
                className={inputClass}
                value={form.user_id}
                onChange={(e) => update("user_id", e.target.value)}
              />
            </Field>
            <Field label="Amount ($)">
              <input
                type="number"
                className={inputClass}
                value={form.amount}
                onChange={(e) => update("amount", Number(e.target.value))}
              />
            </Field>
            <Field label="Merchant Category">
              <select
                className={inputClass}
                value={form.merchant_category}
                onChange={(e) => update("merchant_category", e.target.value)}
              >
                {MERCHANT_CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Avg amount (30d)">
              <input
                type="number"
                className={inputClass}
                value={form.avg_amount_30d ?? ""}
                onChange={(e) =>
                  update("avg_amount_30d", e.target.value === "" ? null : Number(e.target.value))
                }
              />
            </Field>
            <div className="col-span-2">
              <Field label="Review text">
                <textarea
                  className={inputClass}
                  rows={2}
                  value={form.review_text ?? ""}
                  onChange={(e) => update("review_text", e.target.value)}
                />
              </Field>
            </div>
          </div>
          <div className="mt-4 flex gap-3">
            <Button onClick={submit} disabled={loading}>
              <Send size={16} />
              {loading ? "Scoring…" : "Score transaction"}
            </Button>
            <Button variant="secondary" onClick={() => setForm(randomTransaction())}>
              <Dices size={16} />
              Randomize
            </Button>
          </div>
          {error ? (
            <div className="mt-4 flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-300">
              <AlertTriangle size={16} />
              {error}
            </div>
          ) : null}
        </Card>

        {/* Result */}
        <Card>
          <CardTitle title="Risk Score" subtitle="Model decision & confidence" icon={<AlertTriangle size={16} />} />
          {result ? (
            <div className="space-y-5">
              <RiskGauge probability={result.fraud_probability} />
              <div className="grid grid-cols-3 gap-3">
                <StatTile
                  label="Decision"
                  value={result.is_fraud ? "FRAUD" : "LEGIT"}
                  accent={result.is_fraud ? "text-red-400" : "text-emerald-400"}
                />
                <StatTile label="Threshold" value={result.threshold.toFixed(2)} />
                <StatTile label="Total" value={formatMs(result.latency.total_ms)} />
              </div>
              <div className="flex items-center gap-2 text-xs text-slate-400">
                feature source:
                <Badge tone={result.feature_source === "feast" ? "green" : "slate"}>
                  {result.feature_source}
                </Badge>
              </div>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center text-sm text-slate-500">
              Submit a transaction to see its risk score.
            </div>
          )}
        </Card>
      </div>

      {/* Latency chart */}
      <Card>
        <CardTitle
          title="Latency Breakdown"
          subtitle="Time spent per stage (ms)"
          icon={<Timer size={16} />}
        />
        {result ? (
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={latencyData} layout="vertical" margin={{ left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
              <XAxis type="number" stroke="#64748b" fontSize={12} />
              <YAxis type="category" dataKey="stage" stroke="#94a3b8" fontSize={12} width={110} />
              <Tooltip
                contentStyle={{
                  background: "#0f172a",
                  border: "1px solid #1e293b",
                  borderRadius: 8,
                  color: "#e2e8f0",
                }}
                formatter={(v: number) => [`${v.toFixed(3)} ms`, "latency"]}
              />
              <Bar dataKey="ms" radius={[0, 6, 6, 0]}>
                {latencyData.map((d) => (
                  <Cell key={d.stage} fill={d.fill} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex h-52 items-center justify-center text-sm text-slate-500">
            No latency data yet.
          </div>
        )}
      </Card>
    </div>
  );
}

const inputClass =
  "w-full rounded-lg border border-slate-700 bg-slate-950/60 px-3 py-2 text-sm text-slate-100 outline-none transition-colors focus:border-indigo-500";

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium uppercase tracking-wide text-slate-400">
        {label}
      </span>
      {children}
    </label>
  );
}
