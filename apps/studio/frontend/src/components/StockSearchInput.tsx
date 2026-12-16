import { useEffect, useRef, useState } from "react";
import { searchStocks } from "../api/client";
import type { StockSearchItem } from "../types/api";

interface Props {
  onPick: (item: StockSearchItem) => void | Promise<void>;
  disabled?: boolean;
  placeholder?: string;
}

export default function StockSearchInput({
  onPick,
  disabled,
  placeholder = "输入中文名或代码，如 茅台 / 600519",
}: Props) {
  const [q, setQ] = useState("");
  const [items, setItems] = useState<StockSearchItem[]>([]);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const seq = useRef(0);

  useEffect(() => {
    const onDoc = (e: MouseEvent) => {
      if (!boxRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, []);

  useEffect(() => {
    const query = q.trim();
    if (query.length < 1) {
      setItems([]);
      setOpen(false);
      setErr(null);
      return;
    }
    const id = ++seq.current;
    const t = window.setTimeout(async () => {
      setLoading(true);
      setErr(null);
      try {
        const res = await searchStocks(query, 8, true);
        if (seq.current !== id) return;
        setItems(res.items);
        setOpen(true);
      } catch (e) {
        if (seq.current !== id) return;
        setItems([]);
        setErr(e instanceof Error ? e.message : "搜索失败");
        setOpen(true);
      } finally {
        if (seq.current === id) setLoading(false);
      }
    }, 280);
    return () => window.clearTimeout(t);
  }, [q]);

  const pick = async (item: StockSearchItem) => {
    setOpen(false);
    setQ("");
    setItems([]);
    await onPick(item);
  };

  return (
    <div ref={boxRef} className="relative flex-1 min-w-[240px]">
      <div className="flex gap-2">
        <input
          value={q}
          disabled={disabled}
          onChange={(e) => setQ(e.target.value)}
          onFocus={() => items.length > 0 && setOpen(true)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && items[0]) {
              e.preventDefault();
              void pick(items[0]);
            }
            if (e.key === "Escape") setOpen(false);
          }}
          placeholder={placeholder}
          className="w-full bg-surface-container-low border border-outline-variant rounded px-3 py-2.5 text-sm focus:outline-none focus:border-primary"
        />
      </div>
      {open && (
        <div className="absolute z-30 mt-1 w-full max-h-64 overflow-auto rounded-lg border border-outline-variant bg-surface-container-high shadow-panel">
          {loading && (
            <div className="px-3 py-2 text-xs text-on-surface-variant">搜索中…</div>
          )}
          {err && <div className="px-3 py-2 text-xs text-error">{err}</div>}
          {!loading && !err && items.length === 0 && (
            <div className="px-3 py-2 text-xs text-on-surface-variant">
              无主板匹配。可试中文名或 6 位代码
            </div>
          )}
          {items.map((it) => (
            <button
              key={it.instrument}
              type="button"
              onClick={() => void pick(it)}
              className="w-full text-left px-3 py-2.5 hover:bg-primary-container/40 border-b border-outline-variant/40 last:border-0 flex items-center justify-between gap-2"
            >
              <span>
                <span className="font-medium text-on-surface">{it.name || "—"}</span>
                <span className="ml-2 font-label-mono text-xs text-on-surface-variant">
                  {it.code}
                </span>
              </span>
              <span className="text-[11px] text-gain/90">{it.board || "主板"}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
