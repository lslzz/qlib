import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  addWatchlist,
  fetchFocusBoard,
  fetchPortfolioRankings,
  removeWatchlist,
} from "../api/client";
import type {
  FocusBoardResponse,
  StockSearchItem,
  UniverseRankingsResponse,
} from "../types/api";
import { FocusBoardMeta } from "./EvidenceInfo";
import FocusCard from "./FocusCard";
import StockSearchInput from "./StockSearchInput";

function fmtPct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const sign = v > 0 ? "+" : "";
  return `${sign}${(v * 100).toFixed(digits)}%`;
}

function tone(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v) || v === 0) return "text-on-surface";
  return v > 0 ? "text-gain" : "text-loss";
}

function code6(inst: string): string {
  return inst.replace(/^SH|^SZ|^BJ/, "");
}

export default function RadarBoard() {
  const [rankings, setRankings] = useState<UniverseRankingsResponse | null>(null);
  const [focus, setFocus] = useState<FocusBoardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [industryFilter, setIndustryFilter] = useState<string>("ALL");
  const [searchTerm, setSearchTerm] = useState("");
  const [adding, setAdding] = useState(false);

  const seq = useRef(0);
  const [refreshing, setRefreshing] = useState(false);
  const load = useCallback(async (refreshFocus = false) => {
    const mine = ++seq.current;
    setError(null);
    setRefreshing(true);
    try {
      const [rk, fc] = await Promise.all([
        fetchPortfolioRankings(40),
        fetchFocusBoard(undefined, refreshFocus),
      ]);
      if (mine !== seq.current) return;
      setRankings(rk);
      setFocus(fc);
    } catch (e) {
      if (mine === seq.current) setError(e instanceof Error ? e.message : "加载选股雷达失败");
    } finally {
      if (mine === seq.current) {
        setLoading(false);
        setRefreshing(false);
      }
    }
  }, []);

  useEffect(() => {
    void load(false);
  }, [load]);

  const industries = useMemo(() => {
    const counts = new Map<string, number>();
    for (const item of rankings?.items || []) {
      counts.set(item.l2, (counts.get(item.l2) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [rankings]);

  const filteredItems = useMemo(() => {
    const q = searchTerm.trim().toUpperCase();
    return (rankings?.items || []).filter((item) => {
      if (industryFilter !== "ALL" && item.l2 !== industryFilter) return false;
      if (
        q &&
        !item.instrument.includes(q) &&
        !item.name.toUpperCase().includes(q) &&
        !item.l2.toUpperCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [rankings, industryFilter, searchTerm]);

  const handleAddWatch = async (code: string, name: string) => {
    setAdding(true);
    setToast(null);
    try {
      await addWatchlist(code, name, "特别关注");
      setToast(`已将 ${name || code} 加入我的自选`);
      await load(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "加入自选失败");
    } finally {
      setAdding(false);
    }
  };

  const handlePickSearch = async (item: StockSearchItem) => {
    await handleAddWatch(item.code || item.instrument, item.name);
  };

  const handleRemoveWatch = async (inst: string) => {
    try {
      await removeWatchlist(inst);
      setToast("已移出自选");
      await load(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "移除自选失败");
    }
  };

  const watchItems = focus?.watchlist_items || focus?.items || [];
  const watchedSet = useMemo(
    () => new Set(watchItems.map((x) => x.instrument)),
    [watchItems],
  );

  return (
    <div className="space-y-6">
      {toast && (
        <div className="rounded-lg border border-gain/35 bg-gain/10 px-4 py-2 text-xs text-gain flex justify-between">
          <span>{toast}</span>
          <button onClick={() => setToast(null)}>×</button>
        </div>
      )}
      {error && (
        <div className="rounded-lg border border-loss/40 bg-loss/10 px-4 py-2 text-xs text-loss flex justify-between">
          <span>{error}</span>
          <button onClick={() => void load(false)} className="underline">
            重试
          </button>
        </div>
      )}

      {/* Section 1: Main-Board Top40 Quantitative Cross-Section Radar */}
      <section className="terminal-panel overflow-hidden">
        <div className="p-4 border-b border-outline-variant flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <div className="text-sm font-semibold text-on-surface">
              主板截面排名雷达（Top 40 · Dream-5 v3 5日信号）
            </div>
            <div className="text-xs text-on-surface-variant mt-0.5">
              信号日 {rankings?.asof || "—"} · 可买主板池 {rankings?.total_universe ?? "—"} 只 · 用于观察主线行业热度与候选储备
            </div>
          </div>
          <div className="flex items-center gap-2">
            <input
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="过滤代码 / 名称 / 行业"
              className="bg-surface-container-low border border-outline-variant rounded px-2.5 py-1.5 text-xs w-44 focus:outline-none focus:border-primary"
            />
            <button
              onClick={() => void load(true)}
              className="px-3 py-1.5 rounded bg-surface-container-low border border-outline-variant text-xs hover:bg-surface-container"
            >
              刷新
            </button>
          </div>
        </div>

        {/* Industry filter pills */}
        {industries.length > 0 && (
          <div className="px-4 py-2.5 border-b border-outline-variant/60 flex flex-wrap gap-1.5 bg-surface-container-low/40">
            <button
              onClick={() => setIndustryFilter("ALL")}
              className={`px-2 py-0.5 rounded text-[11px] border ${
                industryFilter === "ALL"
                  ? "border-primary bg-primary/15 text-primary"
                  : "border-outline-variant text-on-surface-variant hover:text-on-surface"
              }`}
            >
              全部 ({rankings?.items.length || 0})
            </button>
            {industries.slice(0, 12).map(([ind, cnt]) => (
              <button
                key={ind}
                onClick={() => setIndustryFilter(ind)}
                className={`px-2 py-0.5 rounded text-[11px] border ${
                  industryFilter === ind
                    ? "border-primary bg-primary/15 text-primary"
                    : "border-outline-variant text-on-surface-variant hover:text-on-surface"
                }`}
              >
                {ind} ({cnt})
              </button>
            ))}
          </div>
        )}

        {loading && !rankings ? (
          <div className="p-10 text-center text-xs text-on-surface-variant">正在加载主板截面排名…</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-surface-container-low text-on-surface-variant">
                <tr>
                  <th className="px-3 py-2 w-12">排名</th>
                  <th className="px-3 py-2">标的</th>
                  <th className="px-3 py-2">二级行业</th>
                  <th className="px-3 py-2 text-right">模型分 / 分位</th>
                  <th className="px-3 py-2 text-right">最新价</th>
                  <th className="px-3 py-2 text-right">涨跌幅</th>
                  <th className="px-3 py-2 text-right">20日波动率</th>
                  <th className="px-3 py-2 text-right">状态 / 操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline-variant/60">
                {filteredItems.map((it) => {
                  const watched = watchedSet.has(it.instrument);
                  return (
                    <tr key={it.instrument} className="hover:bg-surface-container-low/40">
                      <td className="px-3 py-2 font-label-mono text-on-surface-variant">
                        #{it.rank}
                      </td>
                      <td className="px-3 py-2 font-medium">
                        <div className="flex items-center gap-1.5">
                          <span>{it.name}</span>
                          {it.is_held && (
                            <span className="px-1.5 py-0.5 rounded bg-primary/20 text-primary text-[10px]">
                              已持仓
                            </span>
                          )}
                          {it.is_st && (
                            <span className="px-1.5 py-0.5 rounded bg-loss/20 text-loss text-[10px]">
                              ST排雷
                            </span>
                          )}
                        </div>
                        <div className="font-label-mono text-[10px] text-on-surface-variant">
                          {code6(it.instrument)}
                        </div>
                      </td>
                      <td className="px-3 py-2 text-on-surface-variant">{it.l2}</td>
                      <td className="px-3 py-2 text-right font-label-mono tabular-nums">
                        <div>{it.score.toFixed(3)}</div>
                        <div className="text-[10px] text-primary">
                          Top {(100 - it.percentile).toFixed(1)}%
                        </div>
                      </td>
                      <td className="px-3 py-2 text-right font-label-mono tabular-nums">
                        {it.price != null ? it.price.toFixed(2) : "—"}
                      </td>
                      <td className={`px-3 py-2 text-right font-label-mono tabular-nums ${tone(it.change)}`}>
                        {fmtPct(it.change)}
                      </td>
                      <td className="px-3 py-2 text-right font-label-mono tabular-nums text-on-surface-variant">
                        {it.vol_20d != null ? `${(it.vol_20d * 100).toFixed(2)}%` : "—"}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {watched ? (
                          <span className="text-[11px] text-on-surface-variant">已在自选</span>
                        ) : (
                          <button
                            disabled={adding}
                            onClick={() => void handleAddWatch(it.instrument, it.name)}
                            className="text-primary hover:underline text-[11px]"
                          >
                            + 加自选
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Section 2: Clean Watchlist Diagnosis */}
      <section className="space-y-3">
        <div className="terminal-panel p-4 flex flex-col md:flex-row md:items-center gap-3">
          <div className="shrink-0">
            <div className="text-sm font-medium">我的自选股量化诊断 ({watchItems.length})</div>
            <div className="text-xs text-on-surface-variant mt-0.5">
              个股诊断与账户计划分开显示；账户计划直接来自执行台
            </div>
          </div>
          <StockSearchInput onPick={handlePickSearch} disabled={adding} />
          <button
            onClick={() => void load(true)}
            disabled={refreshing}
            className="shrink-0 border border-outline-variant px-3 py-1.5 rounded text-xs text-on-surface-variant hover:text-on-surface disabled:opacity-50"
          >
            {refreshing ? "刷新中…" : "刷新诊断"}
          </button>
        </div>
        {focus && <FocusBoardMeta board={focus} />}

        {watchItems.length === 0 ? (
          <div className="terminal-panel p-8 text-center text-xs text-on-surface-variant">
            暂无自选股。可在上方 Top40 榜单点「+ 加自选」，或使用搜索框添加关注标的。
          </div>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
            {watchItems.map((it) => (
              <FocusCard key={it.instrument} item={it} onRemove={handleRemoveWatch} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
