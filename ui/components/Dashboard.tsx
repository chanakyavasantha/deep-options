"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import MetricCard from "./MetricCard";
import TradeLog from "./TradeLog";

type TabKey = "overview" | "trades" | "config";

interface TrainingStatus {
  status: "idle" | "running" | "done" | "error";
  algorithm?: "dqn" | "ppo";
  run_id?: string | null;
  episode?: number;
  total_episodes?: number;
  timesteps?: number;
  total_timesteps?: number;
  mean_reward?: number | null;
  epsilon?: number | null;
  loss?: number | null;
  message?: string;
}

interface Metrics {
  status?: string;
  run_id?: string;
  algorithm?: string;
  mean_episode_return?: number;
  sharpe_ratio?: number;
  max_drawdown?: number;
  win_rate?: number;
  mean_trades_per_ep?: number;
  buy_and_hold_return?: number;
  excess_return?: number;
}

interface EquityResponse {
  series: Array<{ step: number; portfolio_value: number }>;
}
interface EquityPoint {
  step: number;
  portfolio_value: number;
  pnl_dollars: number;
  return_pct: number;
}

interface TrainForm {
  algorithm: "dqn" | "ppo";
  train_start: string;
  train_end: string;
  test_start: string;
  test_end: string;
  episodes: number;
  timesteps: number;
  eval_episodes: number;
  target_dte: number;
  episode_length: number;
  seed: number;
}

const API = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

const defaultForm: TrainForm = {
  algorithm: "dqn",
  train_start: "2018-01-01",
  train_end: "2022-12-31",
  test_start: "2023-01-01",
  test_end: "2023-12-31",
  episodes: 200,
  timesteps: 120000,
  eval_episodes: 50,
  target_dte: 30,
  episode_length: 60,
  seed: 42,
};

function fmtPct(value?: number) {
  if (typeof value !== "number") return "—";
  return `${(value * 100).toFixed(2)}%`;
}

function fmtNum(value?: number, digits = 3) {
  if (typeof value !== "number") return "—";
  return value.toFixed(digits);
}

export default function Dashboard() {
  const [tab, setTab] = useState<TabKey>("overview");
  const [status, setStatus] = useState<TrainingStatus>({ status: "idle", message: "Waiting for run" });
  const [metrics, setMetrics] = useState<Metrics>({});
  const [equity, setEquity] = useState<EquityPoint[]>([]);
  const [trades, setTrades] = useState<Array<Record<string, unknown>>>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState<TrainForm>(defaultForm);

  const statusText = useMemo(() => {
    if (status.status === "running") {
      if (status.algorithm === "dqn") {
        return `Training DQN: episode ${status.episode ?? 0}/${status.total_episodes ?? 0}`;
      }
      return `Training PPO: ${status.timesteps ?? 0}/${status.total_timesteps ?? 0} timesteps`;
    }
    if (status.status === "done") return "Latest run complete";
    if (status.status === "error") return `Error: ${status.message ?? "Unknown failure"}`;
    return "Idle";
  }, [status]);

  async function loadAll() {
    setLoading(true);
    setError(null);
    try {
      const [statusRes, metricsRes, equityRes, tradesRes] = await Promise.all([
        fetch(`${API}/api/training/status`),
        fetch(`${API}/api/portfolio/metrics`),
        fetch(`${API}/api/portfolio/equity`),
        fetch(`${API}/api/portfolio/trades?limit=100`),
      ]);

      const [statusJson, metricsJson, equityJson, tradesJson] = await Promise.all([
        statusRes.json(),
        metricsRes.json(),
        equityRes.json(),
        tradesRes.json(),
      ]);

      setStatus(statusJson);
      setMetrics(metricsJson);
      const rawSeries = (equityJson as EquityResponse).series ?? [];
      const base = rawSeries.length > 0 ? Number(rawSeries[0].portfolio_value) : 100000;
      const normalizedSeries: EquityPoint[] = rawSeries.map((p) => {
        const value = Number(p.portfolio_value);
        const pnl = value - base;
        const ret = base !== 0 ? (pnl / base) * 100 : 0;
        return {
          step: Number(p.step),
          portfolio_value: value,
          pnl_dollars: pnl,
          return_pct: ret,
        };
      });
      setEquity(normalizedSeries);
      setTrades(Array.isArray(tradesJson) ? tradesJson : []);
    } catch {
      setError("Unable to connect to backend API");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadAll();
    const interval = setInterval(loadAll, 4000);
    return () => clearInterval(interval);
  }, []);

  async function startTraining(e: FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      const res = await fetch(`${API}/api/training/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      if (!res.ok) {
        const body = await res.json();
        throw new Error(body.detail || "Unable to start training");
      }
      await loadAll();
      setTab("overview");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to start training");
    }
  }

  async function stopTraining() {
    try {
      const res = await fetch(`${API}/api/training/stop`, { method: "POST" });
      if (!res.ok) {
        const body = await res.json();
        throw new Error(body.detail || "Unable to stop training");
      }
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to stop training");
    }
  }

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 font-sans">
      <header className="border-b border-gray-800 px-8 py-4 flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold tracking-tight">DeepOptions</h1>
          <p className="text-xs text-gray-500">Deliverable 3 Dashboard · FastAPI + Next.js</p>
        </div>
        <span
          className={`inline-flex items-center gap-2 text-xs px-3 py-1 rounded-full border ${
            status.status === "running"
              ? "bg-amber-900/40 text-amber-400 border-amber-800"
              : status.status === "done"
              ? "bg-emerald-900/40 text-emerald-400 border-emerald-800"
              : status.status === "error"
              ? "bg-red-900/40 text-red-400 border-red-800"
              : "bg-gray-900 text-gray-300 border-gray-700"
          }`}
        >
          <span className={`w-2 h-2 rounded-full ${status.status === "running" ? "bg-amber-400 animate-pulse" : "bg-gray-500"}`} />
          {statusText}
        </span>
      </header>

      <nav className="px-8 pt-4 flex gap-4 border-b border-gray-800">
        {(["overview", "trades", "config"] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`pb-3 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab === t ? "border-indigo-500 text-indigo-400" : "border-transparent text-gray-500 hover:text-gray-300"
            }`}
          >
            {t}
          </button>
        ))}
      </nav>

      <main className="px-8 py-6 space-y-6">
        {error && <div className="text-sm text-red-300 bg-red-900/30 border border-red-800 rounded-lg px-4 py-2">{error}</div>}

        {tab === "overview" && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <MetricCard
                label="Mean Return"
                value={fmtPct(metrics.mean_episode_return)}
                subtext={`B&H ${fmtPct(metrics.buy_and_hold_return)}`}
                trend={typeof metrics.mean_episode_return === "number" && metrics.mean_episode_return >= 0 ? "up" : "down"}
              />
              <MetricCard label="Sharpe Ratio" value={fmtNum(metrics.sharpe_ratio)} trend={typeof metrics.sharpe_ratio === "number" && metrics.sharpe_ratio >= 0 ? "up" : "down"} />
              <MetricCard label="Max Drawdown" value={fmtPct(metrics.max_drawdown)} trend="down" />
              <MetricCard label="Win Rate" value={fmtPct(metrics.win_rate)} trend={typeof metrics.win_rate === "number" && metrics.win_rate >= 0.5 ? "up" : "neutral"} />
            </div>

            <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
              <h2 className="text-sm font-semibold text-gray-300 mb-4">Equity Curve — Latest Evaluation Episode (Return %)</h2>
              {loading ? (
                <p className="text-xs text-gray-500">Loading chart...</p>
              ) : equity.length === 0 ? (
                <p className="text-xs text-gray-500">No equity curve available yet.</p>
              ) : (
                <ResponsiveContainer width="100%" height={280}>
                  <LineChart data={equity}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                    <XAxis dataKey="step" tick={{ fontSize: 11, fill: "#6b7280" }} />
                    <YAxis
                      tick={{ fontSize: 11, fill: "#6b7280" }}
                      tickFormatter={(v) => `${Number(v).toFixed(2)}%`}
                    />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#111827", border: "1px solid #374151", borderRadius: 8 }}
                      labelStyle={{ color: "#9ca3af" }}
                      formatter={(_, __, item) => {
                        const p = item?.payload as EquityPoint;
                        if (!p) return ["—", "Value"];
                        return [
                          `${p.return_pct.toFixed(3)}%  (PnL ${p.pnl_dollars >= 0 ? "+" : ""}$${p.pnl_dollars.toFixed(2)})`,
                          "Return",
                        ];
                      }}
                    />
                    <ReferenceLine y={0} stroke="#374151" />
                    <Line type="monotone" dataKey="return_pct" stroke="#6366f1" strokeWidth={2} dot={false} name="Return %" />
                  </LineChart>
                </ResponsiveContainer>
              )}
              <p className="text-xs text-gray-600 mt-2">
                Run: {metrics.run_id ?? "—"} | Algo: {metrics.algorithm ?? "—"} | Excess return: {fmtPct(metrics.excess_return)}
              </p>
            </div>
          </>
        )}

        {tab === "trades" && <TradeLog trades={trades} loading={loading} />}

        {tab === "config" && (
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 max-w-2xl space-y-4">
            <h2 className="text-sm font-semibold text-gray-300">Training Controls</h2>
            <form className="grid grid-cols-1 md:grid-cols-2 gap-4" onSubmit={startTraining}>
              <label className="text-xs text-gray-400">
                Algorithm
                <select
                  className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm"
                  value={form.algorithm}
                  onChange={(e) => setForm({ ...form, algorithm: e.target.value as "dqn" | "ppo" })}
                >
                  <option value="dqn">DQN</option>
                  <option value="ppo">PPO</option>
                </select>
              </label>
              <label className="text-xs text-gray-400">
                Seed
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" type="number" value={form.seed} onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })} />
              </label>
              <label className="text-xs text-gray-400">
                Train Start
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" value={form.train_start} onChange={(e) => setForm({ ...form, train_start: e.target.value })} />
              </label>
              <label className="text-xs text-gray-400">
                Train End
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" value={form.train_end} onChange={(e) => setForm({ ...form, train_end: e.target.value })} />
              </label>
              <label className="text-xs text-gray-400">
                Test Start
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" value={form.test_start} onChange={(e) => setForm({ ...form, test_start: e.target.value })} />
              </label>
              <label className="text-xs text-gray-400">
                Test End
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" value={form.test_end} onChange={(e) => setForm({ ...form, test_end: e.target.value })} />
              </label>
              <label className="text-xs text-gray-400">
                Episodes (DQN)
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" type="number" value={form.episodes} onChange={(e) => setForm({ ...form, episodes: Number(e.target.value) })} />
              </label>
              <label className="text-xs text-gray-400">
                Timesteps (PPO)
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" type="number" value={form.timesteps} onChange={(e) => setForm({ ...form, timesteps: Number(e.target.value) })} />
              </label>
              <label className="text-xs text-gray-400">
                Eval Episodes
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" type="number" value={form.eval_episodes} onChange={(e) => setForm({ ...form, eval_episodes: Number(e.target.value) })} />
              </label>
              <label className="text-xs text-gray-400">
                Episode Length
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" type="number" value={form.episode_length} onChange={(e) => setForm({ ...form, episode_length: Number(e.target.value) })} />
              </label>
              <label className="text-xs text-gray-400">
                Target DTE
                <input className="mt-1 w-full bg-gray-800 border border-gray-700 rounded px-2 py-2 text-sm" type="number" value={form.target_dte} onChange={(e) => setForm({ ...form, target_dte: Number(e.target.value) })} />
              </label>
              <div className="flex gap-2 items-end">
                <button className="px-4 py-2 rounded bg-indigo-600 hover:bg-indigo-500 text-sm font-medium" type="submit">
                  Start Training
                </button>
                <button className="px-4 py-2 rounded bg-gray-700 hover:bg-gray-600 text-sm font-medium" type="button" onClick={stopTraining}>
                  Stop
                </button>
              </div>
            </form>
            <p className="text-xs text-gray-500">
              API base: <code>{API}</code>
            </p>
          </div>
        )}
      </main>
    </div>
  );
}
