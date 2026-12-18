import { useState } from "react";
import { upsertPortfolioPosition } from "../api/client";
import type { StockSearchItem } from "../types/api";
import StockSearchInput from "./StockSearchInput";

interface Props {
  open: boolean;
  initial?: {
    instrument: string;
    name: string;
    shares: number;
    avg_cost: number;
    entry_date?: string;
  } | null;
  onClose: () => void;
  onSaved: () => Promise<void> | void;
}

export default function PositionModal({ open, initial, onClose, onSaved }: Props) {
  const [instrument, setInstrument] = useState(initial?.instrument || "");
  const [name, setName] = useState(initial?.name || "");
  const [shares, setShares] = useState(String(initial?.shares ?? 1000));
  const [avgCost, setAvgCost] = useState(String(initial?.avg_cost ?? ""));
  const [entryDate, setEntryDate] = useState(
    initial?.entry_date || new Date().toISOString().slice(0, 10),
  );
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  if (!open) return null;

  const handlePick = (item: StockSearchItem) => {
    setInstrument(item.instrument);
    setName(item.name);
    setErr(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    const s = Number(shares);
    const c = Number(avgCost);
    if (!instrument.trim()) {
      setErr("请先搜索或输入主板股票代码（如 SH600183 或 600183）");
      return;
    }
    if (!Number.isFinite(s) || s < 0) {
      setErr("持仓股数必须为非负整数（建议 100 股整数倍）");
      return;
    }
    if (!Number.isFinite(c) || c <= 0) {
      setErr("请输入有效的持仓成本价");
      return;
    }
    setSaving(true);
    try {
      await upsertPortfolioPosition({
        instrument: instrument.trim(),
        name: name.trim(),
        shares: Math.round(s),
        avg_cost: c,
        entry_date: entryDate,
      });
      await onSaved();
      onClose();
    } catch (e2) {
      setErr(e2 instanceof Error ? e2.message : "保存失败");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4">
      <div className="terminal-panel w-full max-w-lg p-5 space-y-4">
        <div className="flex items-center justify-between border-b border-outline-variant pb-3">
          <div>
            <div className="font-label-mono text-[10px] tracking-[0.2em] text-primary">
              PORTFOLIO LEDGER
            </div>
            <h4 className="text-base font-semibold text-on-surface mt-0.5">
              {initial ? "编辑持仓记录" : "手工录入实盘持仓"}
            </h4>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-on-surface-variant hover:text-on-surface p-1 rounded"
          >
            <span className="material-symbols-outlined text-[20px]">close</span>
          </button>
        </div>

        {!initial && (
          <div className="space-y-1.5">
            <label className="text-xs text-on-surface-variant">
              搜索股票（仅主板 60/00）
            </label>
            <StockSearchInput onPick={handlePick} />
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-on-surface-variant mb-1">
                证券代码
              </label>
              <input
                value={instrument}
                onChange={(e) => setInstrument(e.target.value)}
                disabled={Boolean(initial)}
                placeholder="如 600183"
                className="w-full bg-surface-container-low border border-outline-variant rounded px-2.5 py-1.5 text-sm font-label-mono text-on-surface focus:outline-none focus:border-primary disabled:opacity-60"
              />
            </div>
            <div>
              <label className="block text-xs text-on-surface-variant mb-1">
                股票名称
              </label>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="可留空自动匹配"
                className="w-full bg-surface-container-low border border-outline-variant rounded px-2.5 py-1.5 text-sm text-on-surface focus:outline-none focus:border-primary"
              />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="block text-xs text-on-surface-variant mb-1">
                持仓股数（股）
              </label>
              <input
                type="number"
                step={100}
                min={0}
                value={shares}
                onChange={(e) => setShares(e.target.value)}
                className="w-full bg-surface-container-low border border-outline-variant rounded px-2.5 py-1.5 text-sm font-label-mono text-on-surface focus:outline-none focus:border-primary"
              />
            </div>
            <div>
              <label className="block text-xs text-on-surface-variant mb-1">
                成本价（元）
              </label>
              <input
                type="number"
                step="0.01"
                min="0.01"
                value={avgCost}
                onChange={(e) => setAvgCost(e.target.value)}
                placeholder="如 28.50"
                className="w-full bg-surface-container-low border border-outline-variant rounded px-2.5 py-1.5 text-sm font-label-mono text-on-surface focus:outline-none focus:border-primary"
              />
            </div>
            <div>
              <label className="block text-xs text-on-surface-variant mb-1">
                建仓日期
              </label>
              <input
                type="date"
                value={entryDate}
                onChange={(e) => setEntryDate(e.target.value)}
                className="w-full bg-surface-container-low border border-outline-variant rounded px-2.5 py-1.5 text-sm font-label-mono text-on-surface focus:outline-none focus:border-primary"
              />
            </div>
          </div>

          {err && (
            <div className="text-xs text-loss bg-loss/10 border border-loss/30 rounded px-3 py-2">
              {err}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2 border-t border-outline-variant">
            <button
              type="button"
              onClick={onClose}
              className="px-3.5 py-1.5 rounded text-sm border border-outline-variant text-on-surface-variant hover:bg-surface-container-low"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={saving}
              className="px-4 py-1.5 rounded text-sm bg-primary text-on-primary hover:opacity-90 disabled:opacity-50"
            >
              {saving ? "保存中…" : "写入账本"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
