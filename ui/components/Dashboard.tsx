"use client";

import { useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine,
} from "recharts";
import MetricCard from "./MetricCard";
import TradeLog from "./TradeLog";

// Placeholder equity curve data — will be replaced by live API data
const mockEquityCurve = Array.from({ length: 60 }, (_, i) => {
  const t = i / 59;
  return {
    step: i + 1,
    pnl: +(10000 * (Math.sin(t * Math.PI * 2) * 0.3 + t * 0.5 + (Math.random() - 0.5) * 0.1)).toFixed(2),
    benchmark: +(10000 * t * 0.3).toFixed(2),
  };
});

export default function Dashboard() {
  const [tab, setTab] = useState<"overview" | "trades" | "config">("overview");

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 font-sans">
      {/* Header */}
      <header className="border-b border-gray-800 px-8 py-4 flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold tracking-tight">DeepOptions</h1>
          <p className="text-xs text-gray-500">DRL Agent · SPY Options · EOD</p>
        </div>
        <span className="inline-flex items-center gap-2 text-xs px-3 py-1 rounded-full bg-amber-900/40 text-amber-400 border border-amber-800">
          <span className="w-2 h-2 rounded-full bg-amber-400 animate-pulse" />
          Training paused — run setup.ipynb first
        </span>
      </header>

      {/* Tabs */}
      <nav className="px-8 pt-4 flex gap-4 border-b border-gray-800">
        {(["overview", "trades", "config"] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`pb-3 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab === t
                ? "border-indigo-500 text-indigo-400"
                : "border-transparent text-gray-500 hover:text-gray-300"
            }`}
          >
            {t}
          </button>
        ))}
      </nav>

      <main className="px-8 py-6 space-y-6">
        {tab === "overview" && (
          <>
            {/* Metric cards */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <MetricCard label="Cumulative PnL" value="—" subtext="Connect backend to populate" trend="neutral" />
              <MetricCard label="Sharpe Ratio" value="—" subtext="Risk-adjusted returns" trend="neutral" />
              <MetricCard label="Max Drawdown" value="—" subtext="Peak-to-trough" trend="neutral" />
              <MetricCard label="Win Rate" value="—" subtext="Closed positions" trend="neutral" />
            </div>

            {/* Equity curve */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
              <h2 className="text-sm font-semibold text-gray-300 mb-4">
                Equity Curve — DQN Agent vs Buy &amp; Hold (placeholder)
              </h2>
              <ResponsiveContainer width="100%" height={280}>
                <LineChart data={mockEquityCurve}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="step" tick={{ fontSize: 11, fill: "#6b7280" }} label={{ value: "Episode Step", position: "insideBottom", offset: -2, fill: "#6b7280", fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11, fill: "#6b7280" }} tickFormatter={(v) => `$${v.toLocaleString()}`} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#111827", border: "1px solid #374151", borderRadius: 8 }}
                    labelStyle={{ color: "#9ca3af" }}
                    formatter={(v: number) => [`$${v.toLocaleString()}`, ""]}
                  />
                  <ReferenceLine y={0} stroke="#374151" />
                  <Line type="monotone" dataKey="pnl" stroke="#6366f1" strokeWidth={2} dot={false} name="DQN Agent" />
                  <Line type="monotone" dataKey="benchmark" stroke="#10b981" strokeWidth={1.5} dot={false} strokeDasharray="4 2" name="Buy & Hold" />
                </LineChart>
              </ResponsiveContainer>
              <p className="text-xs text-gray-600 mt-2">
                Placeholder data. Real metrics stream from FastAPI /api/metrics once training runs.
              </p>
            </div>

            {/* Model info */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
                <h3 className="text-sm font-semibold text-gray-300 mb-3">Agent Configuration</h3>
                <table className="w-full text-xs text-gray-400">
                  <tbody>
                    {[
                      ["Algorithm", "Dueling DQN"],
                      ["State dim", "10"],
                      ["Actions", "Hold / Buy Call / Buy Put / Close"],
                      ["Reward", "Sharpe-weighted PnL"],
                      ["Universe", "SPY ATM options"],
                      ["DTE range", "7 – 60 days"],
                    ].map(([k, v]) => (
                      <tr key={k} className="border-b border-gray-800">
                        <td className="py-1.5 font-medium text-gray-500">{k}</td>
                        <td className="py-1.5 text-right">{v}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
                <h3 className="text-sm font-semibold text-gray-300 mb-3">Data Summary</h3>
                <table className="w-full text-xs text-gray-400">
                  <tbody>
                    {[
                      ["Source", "OptionsDX EOD"],
                      ["Underlying", "SPY"],
                      ["Coverage", "2016 – 2023"],
                      ["Granularity", "Daily (EOD)"],
                      ["Features", "IV, Greeks, Bid/Ask, DTE"],
                      ["Train / Test", "2016–2022 / 2023"],
                    ].map(([k, v]) => (
                      <tr key={k} className="border-b border-gray-800">
                        <td className="py-1.5 font-medium text-gray-500">{k}</td>
                        <td className="py-1.5 text-right">{v}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {tab === "trades" && <TradeLog />}

        {tab === "config" && (
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 max-w-lg">
            <h2 className="text-sm font-semibold text-gray-300 mb-4">Backend Connection</h2>
            <p className="text-xs text-gray-500 mb-4">
              The dashboard connects to a FastAPI backend running locally. Start it with:
            </p>
            <pre className="bg-gray-800 rounded-lg p-3 text-xs text-emerald-400 overflow-x-auto">
              cd backend{"\n"}uvicorn main:app --reload --port 8000
            </pre>
            <p className="text-xs text-gray-600 mt-3">API base: http://localhost:8000</p>
          </div>
        )}
      </main>
    </div>
  );
}
