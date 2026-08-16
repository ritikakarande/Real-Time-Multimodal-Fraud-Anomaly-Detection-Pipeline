import { Pause, Play, Radio, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge, Button, Card, CardTitle, StatTile } from "../components/ui";
import { api } from "../lib/api";
import { randomTransaction } from "../lib/sample";
import { riskLevel } from "../lib/utils";

interface FeedRow {
  id: number;
  user_id: string;
  amount: number;
  merchant: string;
  probability: number;
  is_fraud: boolean;
}

const MAX_ROWS = 25;
const MAX_POINTS = 40;

export function StreamSimulator() {
  const [running, setRunning] = useState(false);
  const [feed, setFeed] = useState<FeedRow[]>([]);
  const [series, setSeries] = useState<{ t: number; probability: number }[]>([]);
  const [stats, setStats] = useState({ total: 0, fraud: 0 });
  const busy = useRef(false);
  const counter = useRef(0);

  useEffect(() => {
    if (!running) return;
    const tick = async () => {
      if (busy.current) return;
      busy.current = true;
      try {
        const txn = randomTransaction();
        const res = await api.predict(txn);
        const id = counter.current++;
        setFeed((prev) =>
          [
            {
              id,
              user_id: res.user_id,
              amount: txn.amount,
              merchant: txn.merchant_category,
              probability: res.fraud_probability,
              is_fraud: res.is_fraud,
            },
            ...prev,
          ].slice(0, MAX_ROWS),
        );
        setSeries((prev) =>
          [...prev, { t: id, probability: res.fraud_probability }].slice(-MAX_POINTS),
        );
        setStats((prev) => ({
          total: prev.total + 1,
          fraud: prev.fraud + (res.is_fraud ? 1 : 0),
        }));
      } catch {
        setRunning(false);
      } finally {
        busy.current = false;
      }
    };
    const timer = setInterval(tick, 500);
    return () => clearInterval(timer);
  }, [running]);

  function reset() {
    setFeed([]);
    setSeries([]);
    setStats({ total: 0, fraud: 0 });
  }

  const fraudRate = stats.total > 0 ? (100 * stats.fraud) / stats.total : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Streaming Event Simulator</h1>
          <p className="text-sm text-slate-400">
            Streams a synthetic transaction to the API every 500ms.
          </p>
        </div>
        <div className="flex gap-3">
          <Button
            variant={running ? "danger" : "primary"}
            onClick={() => setRunning((r) => !r)}
          >
            {running ? <Pause size={16} /> : <Play size={16} />}
            {running ? "Pause" : "Start stream"}
          </Button>
          <Button variant="secondary" onClick={reset}>
            <Trash2 size={16} />
            Clear
          </Button>
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <StatTile label="Processed" value={stats.total} />
        <StatTile label="Flagged fraud" value={stats.fraud} accent="text-red-400" />
        <StatTile label="Fraud rate" value={`${fraudRate.toFixed(1)}%`} accent="text-amber-400" />
      </div>

      <Card>
        <CardTitle title="Live Risk Stream" subtitle="Fraud probability over time" icon={<Radio size={16} />} />
        <ResponsiveContainer width="100%" height={200}>
          <AreaChart data={series}>
            <defs>
              <linearGradient id="riskFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#6366f1" stopOpacity={0.6} />
                <stop offset="100%" stopColor="#6366f1" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="t" stroke="#64748b" fontSize={11} />
            <YAxis domain={[0, 1]} stroke="#64748b" fontSize={11} />
            <Tooltip
              contentStyle={{
                background: "#0f172a",
                border: "1px solid #1e293b",
                borderRadius: 8,
                color: "#e2e8f0",
              }}
              formatter={(v: number) => [v.toFixed(3), "probability"]}
            />
            <Area
              type="monotone"
              dataKey="probability"
              stroke="#818cf8"
              strokeWidth={2}
              fill="url(#riskFill)"
              isAnimationActive={false}
            />
          </AreaChart>
        </ResponsiveContainer>
      </Card>

      <Card>
        <CardTitle title="Transaction Feed" subtitle={`Latest ${MAX_ROWS} events`} icon={<Radio size={16} />} />
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs uppercase tracking-wide text-slate-500">
              <tr className="border-b border-slate-800">
                <th className="py-2 pr-4">User</th>
                <th className="py-2 pr-4">Amount</th>
                <th className="py-2 pr-4">Merchant</th>
                <th className="py-2 pr-4">Risk</th>
                <th className="py-2">Flag</th>
              </tr>
            </thead>
            <tbody>
              {feed.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-slate-500">
                    Press “Start stream” to begin.
                  </td>
                </tr>
              ) : (
                feed.map((row) => {
                  const level = riskLevel(row.probability);
                  return (
                    <tr key={row.id} className="border-b border-slate-900/70">
                      <td className="py-2 pr-4 font-mono text-xs text-slate-300">{row.user_id}</td>
                      <td className="py-2 pr-4 tabular-nums">${row.amount.toFixed(2)}</td>
                      <td className="py-2 pr-4 text-slate-400">{row.merchant}</td>
                      <td className="py-2 pr-4 tabular-nums" style={{ color: level.hex }}>
                        {row.probability.toFixed(3)}
                      </td>
                      <td className="py-2">
                        {row.is_fraud ? (
                          <Badge tone="red">fraud</Badge>
                        ) : (
                          <Badge tone="green">ok</Badge>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
