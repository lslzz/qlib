import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchDecisionOverview } from "../api/client";
import type { DecisionOverviewResponse } from "../types/api";
import { useTranslation } from "../i18n";

function pct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const sign = v > 0 ? "+" : "";
  return `${sign}${(v * 100).toFixed(digits)}%`;
}

function num(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

function toneClass(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v) || v === 0) {
    return "text-on-surface";
  }
  return v > 0 ? "metric-value-gain" : "metric-value-loss";
}

export default function DecisionTerminal() {
  const { t } = useTranslation();
  const [data, setData] = useState<DecisionOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchDecisionOverview(20);
      setData(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load decision overview");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const excessWithCost =
    data?.summary.excess_return_with_cost_annualized_return ?? null;
  const excessNoCost =
    data?.summary.excess_return_without_cost_annualized_return ?? null;
  const ir = data?.summary.excess_return_with_cost_information_ratio ?? null;
  const mdd = data?.summary.excess_return_with_cost_max_drawdown ?? null;

  const chartData = useMemo(() => {
    return (data?.curves || []).map((p) => ({
      date: p.date,
      strategy: p.strategy_nav,
      benchmark: p.benchmark_nav,
      excess: p.excess_nav,
    }));
  }, [data]);

  if (loading) {
    return (
      <div className="py-20 text-center text-on-surface-variant">
        {t("common.loading")}…
      </div>
    );
  }

  if (error) {
    return (
      <div className="terminal-panel p-6 text-error">
        {error}
        <button
          onClick={load}
          className="ml-4 px-3 py-1.5 rounded bg-primary text-on-primary text-sm"
        >
          {t("decision.refresh")}
        </button>
      </div>
    );
  }

  if (!data?.run_id) {
    return (
      <div className="terminal-panel p-8 text-on-surface-variant">
        {t("decision.noRun")}
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="font-label-mono text-label-mono text-primary mb-1">
            QLIB · RESEARCH
          </div>
          <p className="text-sm text-on-surface-variant">
            {t("decision.runMeta")}: {data.experiment_name || "—"} /{" "}
            <span className="font-label-mono text-xs">{data.run_id.slice(0, 8)}</span>
            {data.topk_asof ? ` · ${t("decision.asof")} ${data.topk_asof}` : ""}
          </p>
        </div>
        <button
          onClick={load}
          className="bg-primary text-on-primary px-3 py-1.5 rounded text-sm hover:opacity-90 flex items-center gap-1"
        >
          <span className="material-symbols-outlined text-[16px]">refresh</span>
          {t("decision.refresh")}
        </button>
      </div>

      {/* Hero metrics */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
        <div className="terminal-panel p-5 relative overflow-hidden">
          <div className="text-xs text-on-surface-variant mb-2">
            {t("decision.excessWithCost")}
          </div>
          <div className={`text-hero ${toneClass(excessWithCost)}`}>
            {pct(excessWithCost)}
          </div>
          <div className="text-xs text-muted mt-2">{t("decision.benchmarkHint")}</div>
        </div>
        <div className="terminal-panel p-5">
          <div className="text-xs text-on-surface-variant mb-2">
            {t("decision.excessWithoutCost")}
          </div>
          <div className={`text-3xl font-display tabular-nums ${toneClass(excessNoCost)}`}>
            {pct(excessNoCost)}
          </div>
        </div>
        <div className="terminal-panel p-5">
          <div className="text-xs text-on-surface-variant mb-2">{t("decision.ir")}</div>
          <div className={`text-3xl font-display tabular-nums ${toneClass(ir)}`}>
            {num(ir)}
          </div>
        </div>
        <div className="terminal-panel p-5">
          <div className="text-xs text-on-surface-variant mb-2">{t("decision.mdd")}</div>
          <div className={`text-3xl font-display tabular-nums ${toneClass(mdd)}`}>
            {pct(mdd)}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-5 gap-3">
        <div className="terminal-panel p-4 xl:col-span-3 min-h-[320px]">
          <div className="text-sm text-on-surface mb-3">{t("decision.navCurve")}</div>
          {chartData.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-on-surface-variant text-sm">
              No curve data
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={chartData}>
                <CartesianGrid stroke="#2a3444" strokeDasharray="3 3" />
                <XAxis
                  dataKey="date"
                  tick={{ fill: "#8fa0b5", fontSize: 11 }}
                  minTickGap={40}
                />
                <YAxis tick={{ fill: "#8fa0b5", fontSize: 11 }} domain={["auto", "auto"]} />
                <Tooltip
                  contentStyle={{
                    background: "#151b24",
                    border: "1px solid #2a3444",
                    borderRadius: 6,
                  }}
                  labelStyle={{ color: "#e8eef6" }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="strategy"
                  name="Strategy"
                  stroke="#f04848"
                  dot={false}
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="benchmark"
                  name="Benchmark"
                  stroke="#4f8fdb"
                  dot={false}
                  strokeWidth={1.5}
                />
                <Line
                  type="monotone"
                  dataKey="excess"
                  name="Excess"
                  stroke="#e8b86d"
                  dot={false}
                  strokeWidth={1.25}
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="terminal-panel p-4 xl:col-span-2">
          <div className="flex items-center justify-between mb-3">
            <div className="text-sm text-on-surface">{t("decision.topk")}</div>
            <div className="font-label-mono text-xs text-on-surface-variant">
              N={data.topk.length}
            </div>
          </div>
          <div className="max-h-[280px] overflow-auto">
            <table className="w-full text-sm">
              <thead className="text-on-surface-variant text-xs sticky top-0 bg-surface-container">
                <tr>
                  <th className="text-left py-2 font-medium">#</th>
                  <th className="text-left py-2 font-medium">Code</th>
                  <th className="text-right py-2 font-medium">Score</th>
                </tr>
              </thead>
              <tbody>
                {data.topk.map((row) => (
                  <tr
                    key={`${row.instrument}-${row.rank}`}
                    className="border-t border-outline-variant/60"
                  >
                    <td className="py-2 text-on-surface-variant font-label-mono text-xs">
                      {row.rank}
                    </td>
                    <td className="py-2 font-label-mono text-on-surface">
                      {row.instrument}
                    </td>
                    <td
                      className={`py-2 text-right font-label-mono tabular-nums ${
                        row.score >= 0 ? "text-gain" : "text-loss"
                      }`}
                    >
                      {row.score.toFixed(4)}
                    </td>
                  </tr>
                ))}
                {data.topk.length === 0 && (
                  <tr>
                    <td colSpan={3} className="py-8 text-center text-on-surface-variant">
                      No TopK
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {data.warnings.length > 0 && (
        <div className="terminal-panel p-4 text-xs text-tertiary space-y-1">
          {data.warnings.map((w, i) => (
            <div key={`${i}-${w}`}>{w}</div>
          ))}
        </div>
      )}
    </div>
  );
}
