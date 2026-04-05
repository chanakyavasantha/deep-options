"use client";

const PLACEHOLDER_TRADES = [
  { id: 1, date: "—", action: "BUY CALL", strike: "—", dte: "—", entry: "—", exit: "—", pnl: "—" },
  { id: 2, date: "—", action: "BUY PUT", strike: "—", dte: "—", entry: "—", exit: "—", pnl: "—" },
  { id: 3, date: "—", action: "SELL CLOSE", strike: "—", dte: "—", entry: "—", exit: "—", pnl: "—" },
];

export default function TradeLog() {
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
      <div className="px-5 py-4 border-b border-gray-800">
        <h2 className="text-sm font-semibold text-gray-300">Trade History</h2>
        <p className="text-xs text-gray-500 mt-0.5">Populated from /api/trades once agent is running</p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs text-gray-400">
          <thead>
            <tr className="border-b border-gray-800 text-gray-500">
              {["Date", "Action", "Strike", "DTE", "Entry", "Exit", "PnL"].map((h) => (
                <th key={h} className="px-4 py-3 text-left font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {PLACEHOLDER_TRADES.map((t) => (
              <tr key={t.id} className="border-b border-gray-800/50 hover:bg-gray-800/30">
                <td className="px-4 py-3">{t.date}</td>
                <td className="px-4 py-3">
                  <span className={`px-2 py-0.5 rounded font-medium ${
                    t.action === "BUY CALL" ? "bg-emerald-900/40 text-emerald-400" :
                    t.action === "BUY PUT"  ? "bg-red-900/40 text-red-400" :
                    "bg-gray-800 text-gray-400"
                  }`}>
                    {t.action}
                  </span>
                </td>
                <td className="px-4 py-3">{t.strike}</td>
                <td className="px-4 py-3">{t.dte}</td>
                <td className="px-4 py-3">{t.entry}</td>
                <td className="px-4 py-3">{t.exit}</td>
                <td className="px-4 py-3">{t.pnl}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
