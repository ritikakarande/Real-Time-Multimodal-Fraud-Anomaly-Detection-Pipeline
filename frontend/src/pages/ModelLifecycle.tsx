import { Boxes, GitBranch, Layers, RefreshCw, Trophy } from "lucide-react";
import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge, Button, Card, CardTitle, StatTile } from "../components/ui";
import { api, type HealthResponse } from "../lib/api";

const FEATURE_IMPORTANCE = [
  { feature: "amount_to_avg_ratio", importance: 812 },
  { feature: "amount", importance: 640 },
  { feature: "log_amount", importance: 355 },
  { feature: "avg_amount_30d", importance: 120 },
  { feature: "txn_count_30d", importance: 44 },
  { feature: "merchant_code", importance: 18 },
];

interface ModelVersion {
  version: string;
  stage: "Production" | "Archived";
  roc_auc: number;
  created: string;
}

const INITIAL_VERSIONS: ModelVersion[] = [
  { version: "v3", stage: "Production", roc_auc: 0.998, created: "2026-08-16 00:31" },
  { version: "v2", stage: "Archived", roc_auc: 0.994, created: "2026-08-12 18:04" },
  { version: "v1", stage: "Archived", roc_auc: 0.991, created: "2026-08-10 20:35" },
];

export function ModelLifecycle() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [versions, setVersions] = useState<ModelVersion[]>(INITIAL_VERSIONS);
  const [metrics, setMetrics] = useState({ roc_auc: 0.998, pr_auc: 0.995, f1: 0.982 });
  const [retraining, setRetraining] = useState(false);

  useEffect(() => {
    let active = true;
    api
      .health()
      .then((h) => active && setHealth(h))
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, []);

  function triggerRetrain() {
    setRetraining(true);
    window.setTimeout(() => {
      setVersions((prev) => {
        const nextNum = prev.length + 1;
        const roc = Math.min(0.999, metrics.roc_auc + 0.001);
        setMetrics((m) => ({
          roc_auc: roc,
          pr_auc: Math.min(0.999, m.pr_auc + 0.001),
          f1: Math.min(0.999, m.f1 + 0.002),
        }));
        const promoted: ModelVersion = {
          version: `v${nextNum}`,
          stage: "Production",
          roc_auc: roc,
          created: new Date().toISOString().slice(0, 16).replace("T", " "),
        };
        const archived = prev.map((v) => ({ ...v, stage: "Archived" as const }));
        return [promoted, ...archived];
      });
      setRetraining(false);
    }, 1800);
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Model Lifecycle &amp; MLflow</h1>
          <p className="text-sm text-slate-400">
            Registry status, evaluation metrics, and retraining controls.
          </p>
        </div>
        <Button onClick={triggerRetrain} disabled={retraining}>
          <RefreshCw size={16} className={retraining ? "animate-spin" : ""} />
          {retraining ? "Retraining…" : "Trigger Retrain"}
        </Button>
      </div>

      <div className="grid gap-4 sm:grid-cols-4">
        <StatTile label="ROC-AUC" value={metrics.roc_auc.toFixed(3)} accent="text-emerald-400" />
        <StatTile label="PR-AUC" value={metrics.pr_auc.toFixed(3)} accent="text-emerald-400" />
        <StatTile label="F1 score" value={metrics.f1.toFixed(3)} accent="text-indigo-300" />
        <StatTile
          label="Serving model"
          value={health?.model_loaded ? "loaded" : "pending"}
          hint={health?.model_path ?? "—"}
          accent={health?.model_loaded ? "text-emerald-400" : "text-amber-400"}
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Feature importance */}
        <Card>
          <CardTitle
            title="Feature Importance"
            subtitle="LightGBM tabular branch (gain)"
            icon={<Trophy size={16} />}
          />
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={FEATURE_IMPORTANCE} layout="vertical" margin={{ left: 30 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
              <XAxis type="number" stroke="#64748b" fontSize={11} />
              <YAxis
                type="category"
                dataKey="feature"
                stroke="#94a3b8"
                fontSize={10}
                width={130}
              />
              <Tooltip
                contentStyle={{
                  background: "#0f172a",
                  border: "1px solid #1e293b",
                  borderRadius: 8,
                  color: "#e2e8f0",
                }}
              />
              <Bar dataKey="importance" fill="#818cf8" radius={[0, 6, 6, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Card>

        {/* Registry */}
        <Card>
          <CardTitle
            title="Model Registry"
            subtitle="MLflow versioned artifacts"
            icon={<Boxes size={16} />}
          />
          <div className="space-y-3">
            {versions.map((v) => (
              <div
                key={v.version}
                className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/50 px-4 py-3"
              >
                <div className="flex items-center gap-3">
                  <div className="rounded-lg bg-slate-800 p-2 text-indigo-300">
                    <Layers size={16} />
                  </div>
                  <div>
                    <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
                      fraud_classifier <span className="font-mono text-indigo-300">{v.version}</span>
                    </div>
                    <div className="flex items-center gap-1 text-xs text-slate-500">
                      <GitBranch size={12} /> {v.created}
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-xs tabular-nums text-slate-400">
                    AUC {v.roc_auc.toFixed(3)}
                  </span>
                  <Badge tone={v.stage === "Production" ? "green" : "slate"}>{v.stage}</Badge>
                </div>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
