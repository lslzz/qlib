import { useCallback, useEffect, useMemo, useState } from "react";
import {
  addWatchlist,
  fetchFocusBoard,
  fetchProductionStatus,
  removeWatchlist,
} from "../api/client";
import type {
  FocusBoardResponse,
  FocusItem,
  ProductionStatus,
  StockSearchItem,
} from "../types/api";
import ConstraintBanner from "./ConstraintBanner";
import FocusCard, { stanceLabel } from "./FocusCard";
import StockSearchInput from "./StockSearchInput";

function pulseItems(prod: ProductionStatus | null) {
  const caps = prod?.capabilities || {};
  const hyper = caps.hyperparam;
  const soft = caps.soft_topk || caps.portfolio?.soft_topk;
  const rolling = caps.rolling_online;
  const nested = (caps as Record<string, unknown>).nested_hf as
    | { ok?: boolean }
    | undefined;
  const evalIc = prod?.latest_eval?.ic_main_board?.ic_mean;
  return [
    {
      k: "信号",
      ok: !!prod?.signal_exists,
      detail: prod?.signal_exists ? "已发布" : "缺失",
    },
    {
      k: "IC",
      ok: typeof evalIc === "number",
      detail: typeof evalIc === "number" ? evalIc.toFixed(3) : "—",
    },
    {
      k: "超参",
      ok: !!hyper?.applied?.ok || !!hyper?.ok,
      detail: hyper?.applied?.kwargs?.learning_rate
        ? `lr ${Number(hyper.applied.kwargs.learning_rate).toFixed(3)}`
        : hyper?.n_trials
          ? `${hyper.n_trials} trials`
          : "—",
    },
    {
      k: "组合",
      ok: !!soft?.ok,
      detail: soft?.end ? `SoftTopk ${soft.end}` : rolling ? "Online" : "—",
    },
    {
      k: "进化",
      ok: !!nested?.ok || !!(caps as { rdagent?: { ok?: boolean } }).rdagent?.ok,
      detail: nested?.ok ? "Nested" : "RD/因子",
    },
  ];
}

function StanceRail({
  title,
  tone,
  items,
}: {
  title: string;
  tone: "buy" | "hold" | "sell";
  items: FocusItem[];
}) {
  const border =
    tone === "buy"
      ? "border-gain/70"
      : tone === "sell"
        ? "border-loss/70"
        : "border-outline-variant";
  const titleCls =
    tone === "buy" ? "text-gain" : tone === "sell" ? "text-loss" : "text-on-surface-variant";
  return (
    <div className={`terminal-panel p-3 border-l-2 ${border} min-h-[88px]`}>
      <div className={`text-xs mb-2 flex justify-between ${titleCls}`}>
        <span>{title}</span>
        <span className="font-label-mono opacity-80">{items.length}</span>
      </div>
      {items.length === 0 ? (
        <div className="text-xs text-on-surface-variant">无</div>
      ) : (
        <div className="space-y-1">
          {items.map((x) => (
            <div key={`${tone}-${x.instrument}`} className="text-sm font-medium truncate">
              {x.name}
              {x.gate_detail ? (
                <span className="ml-1 text-[11px] font-normal text-on-surface-variant">
                  {x.gate_detail}
                </span>
              ) : null}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function DecisionDesk() {
  const [data, setData] = useState<FocusBoardResponse | null>(null);
  const [prod, setProd] = useState<ProductionStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const load = useCallback(async (refresh = false) => {
    if (data) setRefreshing(true);
    else setLoading(true);
    setError(null);
    // Production pulse is cheap — paint it first while focus warms.
    void fetchProductionStatus()
      .then((p) => setProd(p))
      .catch(() => setProd(null));
    try {
      setData(await fetchFocusBoard(undefined, refresh));
    } catch (e) {
      setError(e instanceof Error ? e.message : "加载失败");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [data]);

  useEffect(() => {
    void load(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const leaders = data?.leaders || [];
  const watchItems = data?.watchlist_items || data?.items || [];
  const all = useMemo(() => [...leaders, ...watchItems], [leaders, watchItems]);
  const buys = all.filter((x) => x.stance === "BUY");
  const holds = all.filter((x) => x.stance === "HOLD");
  const sells = all.filter((x) => x.stance === "SELL");
  const pulses = pulseItems(prod);
  const mkt = data?.market_state;
  const soft = prod?.capabilities?.soft_topk || prod?.capabilities?.portfolio?.soft_topk;
  const holdings = (soft?.holdings?.holdings || []).slice(0, 8);
  const softRisk = soft?.analysis?.excess_return_with_cost?.risk;
  const eiRisk = prod?.capabilities?.portfolio?.enhanced_indexing?.analysis?.excess_return_with_cost?.risk;

  const onPick = async (item: StockSearchItem) => {
    setAdding(true);
    setToast(null);
    try {
      await addWatchlist(item.code || item.instrument, item.name, "特别关注");
      setToast(`已加入 ${item.name || item.code}`);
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

  return (
    <div className="space-y-5 -mt-2">
      {/* Pulse strip */}
      <section className="relative overflow-hidden rounded-xl border border-outline-variant bg-surface-container-lowest">
        <div
          className="absolute inset-0 opacity-40 pointer-events-none bg-terminal-grid bg-grid"
          aria-hidden
        />
        <div className="relative p-4 md:p-5 flex flex-col lg:flex-row lg:items-end gap-4 justify-between">
          <div>
            <div className="font-label-mono text-[11px] tracking-[0.22em] text-primary">
              QLIB · DECISION DESK
            </div>
            <h3 className="mt-1 text-2xl md:text-[28px] font-semibold tracking-tight text-on-surface">
              今日决策台
            </h3>
            <p className="mt-1.5 text-sm text-on-surface-variant max-w-xl">
              {loading && !data
                ? "正在装载信号…"
                : `信号日 ${data?.asof || "—"}`}
              {data?.run_id ? ` · ${data.run_id.slice(0, 8)}` : ""}
              {mkt ? ` · 市况 ${mkt.label}（${mkt.score}）` : ""}
              {" · 数据以 Qlib 为准 · 管道自动进化"}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {pulses.map((p) => (
              <div
                key={p.k}
                className={`px-2.5 py-1.5 rounded-md border text-xs ${
                  p.ok
                    ? "border-gain/30 bg-gain/10 text-on-surface"
                    : "border-outline-variant bg-surface-container-low text-on-surface-variant"
                }`}
              >
                <span className="text-on-surface-variant mr-1.5">{p.k}</span>
                <span className="font-label-mono">{p.detail}</span>
              </div>
            ))}
            <button
              onClick={() => load(true)}
              disabled={refreshing || (loading && !data)}
              className="ml-1 bg-primary text-on-primary px-3.5 py-1.5 rounded text-sm hover:opacity-90 disabled:opacity-50"
            >
              {refreshing || (loading && !data) ? "刷新中…" : "刷新"}
            </button>
          </div>
        </div>
      </section>

      {loading && !data ? (
        <div className="terminal-panel p-10 text-center text-on-surface-variant text-sm">
          首屏加载中（有缓存时通常 1 秒内）…
        </div>
      ) : null}

      {data ? (
        <>
      <ConstraintBanner
        text={data?.constraint_banner}
        level={mkt?.regime === "bear" ? "block" : "info"}
      />

      {/* Stance temperature */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
        <StanceRail title={`${stanceLabel("BUY")} · BUY`} tone="buy" items={buys} />
        <StanceRail title={`${stanceLabel("HOLD")} · HOLD`} tone="hold" items={holds} />
        <StanceRail title={`${stanceLabel("SELL")} · SELL`} tone="sell" items={sells} />
      </div>

      {(soft?.ok || holdings.length > 0) && (
        <section className="terminal-panel p-4 space-y-3">
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <div className="text-sm font-medium">组合层 · SoftTopk / 增强指数</div>
              <div className="text-xs text-on-surface-variant mt-0.5">
                研究用目标持仓，不下单 · 仅主板
                {soft?.holdings?.asof ? ` · 持仓日 ${soft.holdings.asof}` : ""}
              </div>
            </div>
            <div className="text-[11px] font-label-mono text-on-surface-variant tabular-nums">
              {softRisk?.annualized_return != null
                ? `SoftTopk 含成本年化 ${(softRisk.annualized_return * 100).toFixed(1)}%`
                : ""}
              {eiRisk?.annualized_return != null
                ? ` · EI ${(eiRisk.annualized_return * 100).toFixed(1)}%`
                : ""}
            </div>
          </div>
          {holdings.length === 0 ? (
            <div className="text-xs text-on-surface-variant">暂无主板组合持仓</div>
          ) : (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
              {holdings.map((h) => (
                <div key={h.instrument} className="rounded-md border border-outline-variant px-2.5 py-2">
                  <div className="text-sm font-medium truncate">{h.name || h.instrument}</div>
                  <div className="text-[11px] font-label-mono text-on-surface-variant">
                    {h.instrument.replace(/^SH|^SZ/, "")}
                    {h.weight != null ? ` · ${(h.weight * 100).toFixed(1)}%` : ""}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Leaders */}
      <section>
        <div className="mb-2.5 flex items-baseline justify-between gap-2">
          <div>
            <div className="text-sm font-medium">今日主板龙头</div>
            <div className="text-xs text-on-surface-variant mt-0.5">
              最多 2 只 · 仅当天展示 · 不自动写入自选
            </div>
          </div>
        </div>
        {leaders.length === 0 ? (
          <div className="terminal-panel p-5 text-sm text-on-surface-variant">
            今日无主板龙头候选
          </div>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
            {leaders.map((it) => (
              <FocusCard key={`leader-${it.instrument}`} item={it} />
            ))}
          </div>
        )}
      </section>

      {/* Watchlist */}
      <section className="space-y-3">
        <div className="terminal-panel p-4">
          <div className="flex flex-col md:flex-row md:items-center gap-3">
            <div className="shrink-0">
              <div className="text-sm font-medium">我的自选</div>
              <div className="text-xs text-on-surface-variant mt-0.5">
                每日必诊 · 仅可买主板 · 支持中文名搜索
              </div>
            </div>
            <StockSearchInput onPick={onPick} disabled={adding} />
          </div>
          {toast && <div className="mt-2 text-xs text-gain">{toast}</div>}
          {data?.note ? (
            <p className="text-xs text-on-surface-variant mt-2">{data.note}</p>
          ) : null}
        </div>

        {error && (
          <div className="terminal-panel p-3 text-error text-sm">
            {error}
            <button onClick={() => load(false)} className="ml-3 text-primary">
              重试
            </button>
          </div>
        )}

        <div className="flex items-baseline gap-2 mb-1">
          <div className="text-sm font-medium">自选诊断 {watchItems.length}</div>
          <div className="text-xs text-on-surface-variant">
            Qlib 分位 + 次日倾向 + 资金/相对强弱 · 白话建议
          </div>
        </div>
        {watchItems.length === 0 ? (
          <div className="terminal-panel p-8 text-center text-on-surface-variant text-sm">
            自选为空。用上方搜索加入长期跟踪的主板票。
          </div>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
            {watchItems.map((it) => (
              <FocusCard key={`watch-${it.instrument}`} item={it} onRemove={onRemove} />
            ))}
          </div>
        )}
      </section>

      {data?.warnings?.filter((w) => w && !["cached", "stale-cached"].includes(w)).length ? (
        <div className="text-xs text-tertiary space-y-1">
          {data.warnings
            .filter((w) => w && !["cached", "stale-cached"].includes(w))
            .map((w, i) => (
              <div key={`${i}-${w}`}>⚠ {w}</div>
            ))}
        </div>
      ) : null}
        </>
      ) : null}

      {error && !data ? (
        <div className="terminal-panel p-3 text-error text-sm">
          {error}
          <button onClick={() => load(false)} className="ml-3 text-primary">
            重试
          </button>
        </div>
      ) : null}
    </div>
  );
}
