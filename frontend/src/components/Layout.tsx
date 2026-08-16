import {
  Activity,
  GaugeCircle,
  LineChart,
  Radio,
  ShieldCheck,
  Boxes,
} from "lucide-react";
import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { api, type HealthResponse, API_BASE } from "../lib/api";
import { cn } from "../lib/utils";
import { Badge } from "./ui";

const NAV = [
  { to: "/", label: "Live Tester", icon: GaugeCircle, end: true },
  { to: "/stream", label: "Stream Simulator", icon: Radio, end: false },
  { to: "/monitoring", label: "Drift & Monitoring", icon: LineChart, end: false },
  { to: "/models", label: "Model Lifecycle", icon: Boxes, end: false },
];

function HealthBadge() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let active = true;
    const check = () =>
      api
        .health()
        .then((h) => active && (setHealth(h), setError(false)))
        .catch(() => active && setError(true));
    check();
    const timer = setInterval(check, 5000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  if (error) {
    return <Badge tone="red">API offline</Badge>;
  }
  if (!health) {
    return <Badge tone="slate">connecting…</Badge>;
  }
  return (
    <Badge tone={health.model_loaded ? "green" : "amber"}>
      <ShieldCheck size={13} />
      {health.model_loaded ? "model ready" : "model pending"}
    </Badge>
  );
}

export function Layout() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-200">
      <div className="mx-auto flex max-w-7xl flex-col lg:flex-row">
        {/* Sidebar */}
        <aside className="border-b border-slate-800 lg:min-h-screen lg:w-64 lg:border-b-0 lg:border-r">
          <div className="flex items-center gap-2 px-5 py-5">
            <div className="rounded-xl bg-indigo-600/20 p-2 text-indigo-300">
              <Activity size={22} />
            </div>
            <div>
              <div className="text-sm font-semibold text-slate-100">Fraud MLOps</div>
              <div className="text-xs text-slate-500">real-time control center</div>
            </div>
          </div>
          <nav className="flex gap-1 overflow-x-auto px-3 pb-3 lg:flex-col lg:overflow-visible lg:pb-0">
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  cn(
                    "flex items-center gap-3 whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium transition-colors",
                    isActive
                      ? "bg-indigo-600/15 text-indigo-200"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200",
                  )
                }
              >
                <Icon size={18} />
                {label}
              </NavLink>
            ))}
          </nav>
        </aside>

        {/* Main */}
        <div className="flex-1">
          <header className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
            <div className="text-xs text-slate-500">
              API: <span className="text-slate-300">{API_BASE}</span>
            </div>
            <HealthBadge />
          </header>
          <main className="p-6">
            <Outlet />
          </main>
        </div>
      </div>
    </div>
  );
}
