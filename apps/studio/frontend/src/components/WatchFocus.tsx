import { useCallback, useEffect, useState } from "react";
import {
  addWatchlist,
  fetchFocusBoard,
  removeWatchlist,
} from "../api/client";
import type { FocusBoardResponse, FocusItem } from "../types/api";
import ConstraintBanner from "./ConstraintBanner";

function pct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const sign = v > 0 ? "+" : "";
  return `${sign}${(v * 100).toFixed(digits)}%`;
}

function tone(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v) || v === 0) return "text-on-surface";
  return v > 0 ? "text-gain" : "text-loss";
}

function stanceTone(s: string): string {
  if (s === "BUY") return "bg-gain/20 text-gain";
  if (s === "SELL") return "bg-loss/20 text-loss";
  return "bg-surface-container text-on-surface-variant";
}

function codeShort(inst: string): string {
  return inst.replace(/^SH|^SZ/, "");
}

function moneyYi(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const yi = v / 1e8;
  const sign = yi > 0 ? "+" : "";
  return `${sign}${yi.toFixed(2)}亿`;
}

function PackDots({ pack }: { pack: FocusItem["pack"] }) {
  const cells = [
    { k: "模型", v: pack.qlib_pred },
    { k: "行情", v: pack.quote },
    { k: "K线", v: pack.bars },
    { k: "资金", v: pack.money_flow || "missing" },
    { k: "相对", v: pack.relative_strength || "missing" },
    { k: "回溯", v: pack.retrospective || "missing" },
  ];
  return (
    <div className="flex flex-wrap gap-1.5">
      {cells.map((c) => (
        <span
          key={c.k}
          className={`text-[10px] px-1.5 py-0.5 rounded ${
            c.v === "ok" ? "bg-gain/15 text-gain" : "bg-tertiary/15 text-tertiary"
          }`}
        >
          {c.k}:{c.v === "ok" ? "有" : "缺"}
        </span>
      ))}
    </div>
  );
}

function FocusCard({
  item,
  onRemove,
}: {
  item: FocusItem;
  onRemove?: (code: string) => void;
}) {
  const h = item.horizon;
  const canRemove = item.removable !== false && item.source !== "leader" && onRemove;
  return (
    <div
      className={`terminal-panel p-4 space-y-3 border-l-2 ${
        item.is_today_leader || item.source === "leader"
          ? "border-gain/80"
          : "border-primary/60"
      }`}
    >
      {item.constraints?.banner && (
        <ConstraintBanner
          text={item.constraints.banner}
          level={item.constraints.restricted ? "block" : "warn"}
        />
      )}
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className={`text-xs px-2 py-0.5 rounded font-semibold ${stanceTone(item.stance)}`}>
              {item.stance}
            </span>
            {(item.is_today_leader || item.source === "leader") && (
              <span className="text-[11px] px-1.5 py-0.5 rounded bg-gain/20 text-gain">
                主页龙头{item.leader_rank ? `#${item.leader_rank}` : ""}
              </span>
            )}
            <span className="text-[11px] px-1.5 py-0.5 rounded bg-primary-container text-on-primary-container">
              {item.board || item.asset_type}
            </span>
            <span className="text-[11px] px-1.5 py-0.5 rounded bg-gain/15 text-gain">
              可买主板
            </span>
            <span className="text-lg font-semibold">{item.name}</span>
            <span className="font-label-mono text-sm text-on-surface-variant">
              {codeShort(item.instrument)}
            </span>
          </div>
          <div className="text-xs text-on-surface-variant mt-1">
            {item.qlib_bias_label}
            {item.percentile != null ? ` · 池内分位 ${item.percentile.toFixed(0)}%` : ""}
            {item.ensemble?.label ? ` · ${item.ensemble.label}` : ""}
          </div>
        </div>
        <div className="text-right shrink-0">
          <div className="font-label-mono tabular-nums">{item.close ?? "—"}</div>
          <div className={`font-label-mono text-sm tabular-nums ${tone(item.change)}`}>
            {pct(item.change)}
          </div>
          {canRemove && (
            <button
              onClick={() => onRemove(item.instrument)}
              className="mt-2 text-[11px] text-on-surface-variant hover:text-loss"
            >
              移出自选
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-sm">
        <div className="bg-surface-container-low rounded p-2">
          <div className="text-[11px] text-on-surface-variant">Qlib 分</div>
          <div className="font-label-mono tabular-nums">{item.model_score ?? "无"}</div>
        </div>
        <div className="bg-surface-container-low rounded p-2">
          <div className="text-[11px] text-on-surface-variant">次日倾向</div>
          <div>
            {h.direction_label}{" "}
            <span className="font-label-mono">
              {(h.direction_probability * 100).toFixed(0)}%
            </span>
          </div>
        </div>
        <div className="bg-surface-container-low rounded p-2">
          <div className="text-[11px] text-on-surface-variant">相对强弱</div>
          <div className="text-xs">{item.relative_strength?.vs_index || "—"}</div>
          <div className={`font-label-mono text-xs ${tone(item.relative_strength?.excess_5d)}`}>
            {pct(item.relative_strength?.excess_5d ?? null)}
          </div>
        </div>
        <div className="bg-surface-container-low rounded p-2">
          <div className="text-[11px] text-on-surface-variant">主力资金(5日)</div>
          <div className="text-xs">{item.money_flow?.bias || "—"}</div>
          <div className={`font-label-mono text-xs ${tone(item.money_flow?.five_day_main_net)}`}>
            {moneyYi(item.money_flow?.five_day_main_net)}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs text-on-surface-variant">
        <div>回溯：{item.retrospective?.label || "—"}</div>
        <div>规则健康：{item.rule_health?.label || "—"}</div>
      </div>

      <PackDots pack={item.pack} />

      <div className="text-xs leading-relaxed rounded bg-surface-container-low border border-outline-variant/60 p-2.5">
        <span className="text-tertiary mr-1">建议</span>
        {item.advice}
      </div>
    </div>
  );
}

export default function WatchFocus() {
  const [data, setData] = useState<FocusBoardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [code, setCode] = useState("");
  const [adding, setAdding] = useState(false);

  const [refreshing, setRefreshing] = useState(false);

  const load = useCallback(async (refresh = false) => {
    if (data) setRefreshing(true);
    else setLoading(true);
    setError(null);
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

  const onAdd = async () => {
    if (!code.trim()) return;
    setAdding(true);
    try {
      await addWatchlist(code.trim(), "", "特别关注");
      setCode("");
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

      <ConstraintBanner
        text={data?.constraint_banner}
        level={mkt?.regime === "bear" ? "block" : "info"}
      />

      {/* 一眼信号分组 */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
        <div className="terminal-panel p-3 border-l-2 border-gain/70">
          <div className="text-xs text-gain mb-1">BUY · 可考虑</div>
          {buys.length ? buys.map((x) => (
            <div key={`b-${x.instrument}`} className="text-sm font-medium">
              {x.name}
              <span className="ml-1 text-[11px] text-on-surface-variant">{x.gate_detail}</span>
            </div>
          )) : <div className="text-xs text-on-surface-variant">无</div>}
        </div>
        <div className="terminal-panel p-3 border-l-2 border-outline-variant">
          <div className="text-xs text-on-surface-variant mb-1">HOLD · 观望</div>
          {holds.length ? holds.map((x) => (
            <div key={`h-${x.instrument}`} className="text-sm">
              {x.name}
            </div>
          )) : <div className="text-xs text-on-surface-variant">无</div>}
        </div>
        <div className="terminal-panel p-3 border-l-2 border-loss/70">
          <div className="text-xs text-loss mb-1">SELL · 回避</div>
          {sells.length ? sells.map((x) => (
            <div key={`s-${x.instrument}`} className="text-sm font-medium">
              {x.name}
            </div>
          )) : <div className="text-xs text-on-surface-variant">无</div>}
        </div>
      </div>

      {/* 当日临时龙头：不入库 */}
      <div>
        <div className="mb-2">
          <div className="text-sm font-medium">今日主板龙头（仅当天）</div>
          <div className="text-xs text-on-surface-variant mt-0.5">
            与主页同一套最多 2 只；只展示今天，不会加入或常驻自选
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

      {/* 固定自选：每日必分析 */}
      <div className="terminal-panel p-4">
        <div className="text-sm mb-2">我的自选（每日必分析 · 仅可买主板）</div>
        <div className="flex flex-wrap gap-2">
          <input
            value={code}
            onChange={(e) => setCode(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && onAdd()}
            placeholder="仅主板，如 000657 / 600519"
            className="flex-1 min-w-[200px] bg-surface-container-low border border-outline-variant rounded px-3 py-2 text-sm focus:outline-none focus:border-primary"
          />
          <button
            onClick={onAdd}
            disabled={adding}
            className="bg-primary text-on-primary px-4 py-2 rounded text-sm disabled:opacity-50"
          >
            {adding ? "添加中…" : "加入自选"}
          </button>
        </div>
        <p className="text-xs text-on-surface-variant mt-2">{data?.note}</p>
      </div>

      {error && (
        <div className="terminal-panel p-3 text-error text-sm">
          {error}
          <button onClick={load} className="ml-3 text-primary">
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
            自选为空。添加长期跟踪的主板票；今日龙头不会自动写入这里。
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            {watchItems.map((it) => (
              <FocusCard key={`watch-${it.instrument}`} item={it} onRemove={onRemove} />
            ))}
          </div>
        )}
      </div>

      {data?.warnings?.length ? (
        <div className="text-xs text-tertiary space-y-1">
          {data.warnings.map((w) => (
            <div key={w}>⚠ {w}</div>
          ))}
        </div>
      ) : null}
    </div>
  );
}
