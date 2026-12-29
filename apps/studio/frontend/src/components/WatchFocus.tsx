import { useCallback, useEffect, useRef, useState } from "react";
import {
  addWatchlist,
  fetchFocusBoard,
  removeWatchlist,
} from "../api/client";
import type { FocusBoardResponse, StockSearchItem } from "../types/api";
import ConstraintBanner from "./ConstraintBanner";
import { FocusBoardMeta } from "./EvidenceInfo";
import FocusCard, { stanceLabel } from "./FocusCard";
import StockSearchInput from "./StockSearchInput";

export default function WatchFocus() {
  const [data, setData] = useState<FocusBoardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const seq = useRef(0);
  const load = useCallback(async (refresh = false) => {
    const mine = ++seq.current;
    setRefreshing(true);
    setError(null);
    try {
      const res = await fetchFocusBoard(undefined, refresh);
      if (mine === seq.current) setData(res);
    } catch (e) {
      if (mine === seq.current) setError(e instanceof Error ? e.message : "加载失败");
    } finally {
      if (mine === seq.current) {
        setLoading(false);
        setRefreshing(false);
      }
    }
  }, []);

  useEffect(() => {
    void load(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onPick = async (item: StockSearchItem) => {
    setAdding(true);
    try {
      await addWatchlist(item.code || item.instrument, item.name, "特别关注");
      await load(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "添加失败");
    } finally {
      setAdding(false);
    }
  };

  const onRemove = async (inst: string) => {
    try {
      await removeWatchlist(inst);
      await load(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "移除失败");
    }
  };

  if (loading && !data) {
    return <div className="py-20 text-center text-on-surface-variant">正在加载特别关注…</div>;
  }

  const s = data?.summary;
  const mkt = data?.market_state;
  const leaders = data?.leaders || [];
  const watchItems = data?.watchlist_items || data?.items || [];
  const allSignals = [...leaders, ...watchItems];
  const buys = allSignals.filter((x) => x.stance === "BUY");
  const holds = allSignals.filter((x) => x.stance === "HOLD");
  const sells = allSignals.filter((x) => x.stance === "SELL");

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="font-label-mono text-[11px] tracking-[0.18em] text-primary">
            QLIB · 特别关注
          </div>
          <div className="text-sm text-on-surface-variant mt-1">
            信号日 {data?.asof || "—"}
            {data?.run_id ? ` · run ${data.run_id.slice(0, 8)}` : ""}
            {s ? ` · 龙头 ${s.leader_count ?? leaders.length} · 自选 ${s.watchlist_count ?? watchItems.length}` : ""}
            {mkt ? ` · 市况 ${mkt.label}(${mkt.score})` : ""}
            {refreshing ? " · 刷新中…" : ""}
          </div>
        </div>
        <button
          onClick={() => load(true)}
          disabled={refreshing}
          className="bg-primary text-on-primary px-3 py-1.5 rounded text-sm hover:opacity-90 disabled:opacity-50"
        >
          {refreshing ? "刷新中…" : "刷新"}
        </button>
      </div>

      {data && <FocusBoardMeta board={data} />}
      <ConstraintBanner
        text={data?.constraint_banner}
        level={mkt?.regime === "bear" ? "block" : "info"}
      />

      <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
        <div className="terminal-panel p-3 border-l-2 border-gain/70">
          <div className="text-xs text-gain mb-1">{stanceLabel("BUY")}</div>
          {buys.length ? buys.map((x) => (
            <div key={`b-${x.instrument}`} className="text-sm font-medium">
              {x.name}
              <span className="ml-1 text-[11px] text-on-surface-variant">{x.gate_detail}</span>
            </div>
          )) : <div className="text-xs text-on-surface-variant">无</div>}
        </div>
        <div className="terminal-panel p-3 border-l-2 border-outline-variant">
          <div className="text-xs text-on-surface-variant mb-1">{stanceLabel("HOLD")}</div>
          {holds.length ? holds.map((x) => (
            <div key={`h-${x.instrument}`} className="text-sm">
              {x.name}
            </div>
          )) : <div className="text-xs text-on-surface-variant">无</div>}
        </div>
        <div className="terminal-panel p-3 border-l-2 border-loss/70">
          <div className="text-xs text-loss mb-1">{stanceLabel("SELL")}</div>
          {sells.length ? sells.map((x) => (
            <div key={`s-${x.instrument}`} className="text-sm font-medium">
              {x.name}
            </div>
          )) : <div className="text-xs text-on-surface-variant">无</div>}
        </div>
      </div>

      <div>
        <div className="mb-2">
          <div className="text-sm font-medium">今日主板龙头（仅当天）</div>
          <div className="text-xs text-on-surface-variant mt-0.5">
            与决策台同一套最多 2 只；只展示今天，不会加入或常驻自选
          </div>
        </div>
        {leaders.length === 0 ? (
          <div className="terminal-panel p-4 text-sm text-on-surface-variant">
            今日无主板龙头候选
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            {leaders.map((it) => (
              <FocusCard key={`leader-${it.instrument}`} item={it} />
            ))}
          </div>
        )}
      </div>

      <div className="terminal-panel p-4">
        <div className="text-sm mb-2">我的自选（每日必分析 · 仅可买主板）</div>
        <StockSearchInput onPick={onPick} disabled={adding} />
        <p className="text-xs text-on-surface-variant mt-2">{data?.note}</p>
      </div>

      {error && (
        <div className="terminal-panel p-3 text-error text-sm">
          {error}
          <button onClick={() => load(false)} className="ml-3 text-primary">
            重试
          </button>
        </div>
      )}

      <div>
        <div className="mb-2 text-sm font-medium">
          自选分析 {watchItems.length} 只
          <span className="ml-2 text-xs text-on-surface-variant font-normal">
            每天全量分析；若碰巧也是今日龙头会额外标注
          </span>
        </div>
        {watchItems.length === 0 ? (
          <div className="terminal-panel p-6 text-on-surface-variant text-sm">
            自选为空。用中文名或代码添加长期跟踪的主板票；今日龙头不会自动写入这里。
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            {watchItems.map((it) => (
              <FocusCard key={`watch-${it.instrument}`} item={it} onRemove={onRemove} />
            ))}
          </div>
        )}
      </div>

      {data?.warnings?.filter((w) => w && !["cached", "stale-cached"].includes(w)).length ? (
        <div className="text-xs text-tertiary space-y-1">
          {data.warnings
            .filter((w) => w && !["cached", "stale-cached"].includes(w))
            .map((w, i) => (
              <div key={`${i}-${w}`}>⚠ {w}</div>
            ))}
        </div>
      ) : null}
    </div>
  );
}
