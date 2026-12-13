import { useId } from 'react';
import { canHold, type AccountKind, type Etf, type HoldingTarget } from '../../engine';
import { NumberField } from './NumberField';

interface Props {
  kind: AccountKind;
  holdings: HoldingTarget[];
  etfs: Map<string, Etf>;
  onChange(h: HoldingTarget[]): void;
}

const optionText = (e: Etf) => `${e.name} (${e.ticker})${e.verified ? '' : ' (미확인)'}`;

export function HoldingsEditor({ kind, holdings, etfs, onChange }: Props) {
  const sumId = useId();
  const allowed = [...etfs.values()].filter((e) => canHold(e, kind).ok);
  const sum = holdings.reduce((s, h) => s + h.weight, 0);
  const sumOk = holdings.length === 0 || Math.abs(sum - 1) <= 1e-6;
  const update = (i: number, patch: Partial<HoldingTarget>) =>
    onChange(holdings.map((h, j) => (j === i ? { ...h, ...patch } : h)));
  const addable = allowed.find((e) => !holdings.some((h) => h.etfId === e.id));

  return (
    <div className="flex flex-col gap-2">
      <h4 className="text-sm font-semibold">보유 ETF 비중</h4>
      {holdings.length === 0 && (
        <p className="text-xs text-[var(--text-secondary)]">보유 ETF 없음 — 적립금은 현금으로 남습니다.</p>
      )}
      <ul className="flex flex-col gap-2">
        {holdings.map((h, i) => {
          const etf = etfs.get(h.etfId);
          const name = etf?.name ?? h.etfId;
          const inList = allowed.some((e) => e.id === h.etfId);
          return (
            <li key={`${h.etfId}-${i}`} className="grid grid-cols-[1fr_9rem_auto] items-end gap-2">
              <div className="flex min-w-0 flex-col gap-1">
                <label className="text-xs text-[var(--text-secondary)]" htmlFor={`${sumId}-sel-${i}`}>
                  {`${name} 종목`}
                </label>
                <select
                  id={`${sumId}-sel-${i}`}
                  className="w-full min-w-0 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm"
                  value={h.etfId}
                  onChange={(e) => update(i, { etfId: e.target.value })}
                >
                  {!inList && (
                    <option value={h.etfId}>
                      {etf ? `${optionText(etf)} — 편입 불가` : `${h.etfId} — 알 수 없는 ETF`}
                    </option>
                  )}
                  {allowed
                    .filter((e) => e.id === h.etfId || !holdings.some((o, j) => j !== i && o.etfId === e.id))
                    .map((e) => (
                    <option key={e.id} value={e.id}>
                      {optionText(e)}
                    </option>
                  ))}
                </select>
              </div>
              <NumberField
                label={`${name} 비중`}
                kind="percent"
                step={0.1}
                min={0}
                max={100}
                value={h.weight}
                onChange={(v) => update(i, { weight: Math.max(0, Math.min(1, v)) })}
              />
              <button
                type="button"
                className="mb-0.5 cursor-pointer rounded-md border border-[var(--border)] px-2 py-1 text-xs hover:bg-[var(--page)]"
                aria-label={`${name} 제거`}
                onClick={() => onChange(holdings.filter((_, j) => j !== i))}
              >
                제거
              </button>
            </li>
          );
        })}
      </ul>
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          className="cursor-pointer rounded-md border border-[var(--border)] px-2 py-1 text-xs hover:bg-[var(--page)] disabled:cursor-not-allowed disabled:opacity-50"
          disabled={!addable}
          onClick={() => addable && onChange([...holdings, { etfId: addable.id, weight: 0 }])}
        >
          ETF 추가
        </button>
        <p className="text-xs tabular-nums" aria-live="polite">
          비중 합계 {(sum * 100).toFixed(1)}%{' '}
          <span className={sumOk ? 'text-[var(--text-secondary)]' : 'text-[var(--critical-text)]'}>
            {sumOk ? '' : '(100%가 아님)'}
          </span>
        </p>
      </div>
    </div>
  );
}
