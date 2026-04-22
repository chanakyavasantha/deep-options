"use client";

interface Trade {
  date?: string;
  action?: string;
  strike?: number;
  dte?: number;
  price?: number;
  pnl?: number;
}

interface TradeLogProps {
  trades: Trade[];
  loading?: boolean;
}

export default function TradeLog({ trades, loading = false }: TradeLogProps) {
  const rows = trades.map((t, i) => ({ id: i + 1, ...t }));

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
      <div className="px-5 py-4 border-b border-gray-800">
        <h2 className="text-sm font-semibold text-gray-300">Trade History</h2>
        <p className="text-xs text-gray-500 mt-0.5">Latest evaluated episode from FastAPI</p>
      </div>
      {loading && <p className="px-5 py-4 text-xs text-gray-500">Loading trades...</p>}
      {!loading && rows.length === 0 && (
        <p className="px-5 py-4 text-xs text-gray-500">No trades yet. Run training and evaluation first.</p>
      )}
      <div className="overflow-x-auto">
        <table className="w-full text-xs text-gray-400">
          <thead>
            <tr className="border-b border-gray-800 text-gray-500">
              {["Date", "Action", "Strike", "DTE", "Price", "PnL"].map((h) => (
                <th key={h} className="px-4 py-3 text-left font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((t) => (
              <tr key={t.id} className="border-b border-gray-800/50 hover:bg-gray-800/30">
                <td className="px-4 py-3">{t.date ?? "—"}</td>
                <td className="px-4 py-3">
                  <span className={`px-2 py-0.5 rounded font-medium ${
                    t.action === "BUY_CALL" ? "bg-emerald-900/40 text-emerald-400" :
                    t.action === "BUY_PUT"  ? "bg-red-900/40 text-red-400" :
                    "bg-gray-800 text-gray-400"
                  }`}>
                    {t.action ?? "—"}
                  </span>
                </td>
                <td className="px-4 py-3">{typeof t.strike === "number" ? t.strike.toFixed(2) : "—"}</td>
                <td className="px-4 py-3">{typeof t.dte === "number" ? t.dte : "—"}</td>
                <td className="px-4 py-3">{typeof t.price === "number" ? `$${t.price.toFixed(2)}` : "—"}</td>
                <td className={`px-4 py-3 ${typeof t.pnl === "number" ? (t.pnl >= 0 ? "text-emerald-400" : "text-red-400") : ""}`}>
                  {typeof t.pnl === "number" ? `$${t.pnl.toFixed(2)}` : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
