import { useId, useState } from 'react';
import { INDEX_CHOICES, INDEX_GROUPS, etfIdForKind, type IndexChoice } from '../../data/indexChoices';
import { canHold, type AccountKind, type Etf, type HoldingTarget } from '../../engine';
import { KIND_LABELS } from '../../lib/accountDefaults';
import { holdingLabel, mappedChoice } from '../../lib/holdingLabel';
import { NumberField } from './NumberField';

interface Props {
  kind: AccountKind;
  holdings: HoldingTarget[];
  etfs: Map<string, Etf>;
  onChange(h: HoldingTarget[]): void;
}

const optionText = (e: Etf) => `${e.name} (${e.ticker})${e.verified ? '' : ' (미확인)'}`;

/** 이 계좌에서 지수 선택지가 쓸 ETF id, 또는 쓸 수 없는 이유. */
function resolveChoice(c: IndexChoice, kind: AccountKind, etfs: Map<string, Etf>): { etfId: string } | { reason: string } {
  const id = etfIdForKind(c, kind);
  if (id === null) return { reason: `${KIND_LABELS[kind]} 계좌용 대표 ETF 없음` };
  const etf = etfs.get(id);
  if (!etf) return { reason: '대표 ETF를 찾을 수 없음' };
  const r = canHold(etf, kind);
  return r.ok ? { etfId: id } : { reason: r.reason ?? '편입 불가' };
}

export function HoldingsEditor({ kind, holdings, etfs, onChange }: Props) {
  const sumId = useId();
  const advId = useId();
  const [advanced, setAdvanced] = useState(false);
  const allowed = [...etfs.values()].filter((e) => canHold(e, kind).ok);
  const choices = INDEX_CHOICES.map((c) => ({ c, r: resolveChoice(c, kind, etfs) }));
  const sum = holdings.reduce((s, h) => s + h.weight, 0);
  const sumOk = holdings.length === 0 || Math.abs(sum - 1) <= 1e-6;
  const update = (i: number, patch: Partial<HoldingTarget>) =>
    onChange(holdings.map((h, j) => (j === i ? { ...h, ...patch } : h)));
  const used = (id: string, except?: number) => holdings.some((h, j) => j !== except && h.etfId === id);
  const addId =
    choices.map(({ r }) => ('etfId' in r ? r.etfId : null)).find((id): id is string => id !== null && !used(id)) ??
    allowed.find((e) => !used(e.id))?.id;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h4 className="text-[0.875rem] font-semibold">보유 종목 비중</h4>
        <span className="field-hint">대표 지수를 고르면 이 계좌에 맞는 대표 ETF로 저장됩니다.</span>
      </div>
      {holdings.length === 0 && (
        <p className="field-hint">보유 종목 없음 — 적립금은 현금으로 남습니다.</p>
      )}
      {holdings.length > 0 && (
        <div aria-hidden="true" className="field-label grid grid-cols-[minmax(0,1fr)_7.5rem_auto] gap-2">
          <span>종목(대표 지수)</span>
          <span>비중</span>
          <span className="invisible border border-transparent px-3.5 text-[0.875rem] font-medium">제거</span>
        </div>
      )}
      <ul className="flex flex-col gap-3">
        {holdings.map((h, i) => {
          const etf = etfs.get(h.etfId);
          const name = holdingLabel(h.etfId, kind, etfs);
          const isMapped = mappedChoice(h.etfId, kind) !== undefined;
          const inList = allowed.some((e) => e.id === h.etfId);
          return (
            <li key={`${h.etfId}-${i}`} className="grid grid-cols-[minmax(0,1fr)_7.5rem_auto] items-start gap-2">
              <div className="flex min-w-0 flex-col gap-1">
                <label className="sr-only" htmlFor={`${sumId}-sel-${i}`}>
                  {`${name} 종목`}
                </label>
                <select
                  id={`${sumId}-sel-${i}`}
                  className="field-input"
                  value={h.etfId}
                  onChange={(e) => update(i, { etfId: e.target.value })}
                >
                  {!isMapped && (
                    <option value={h.etfId}>
                      {etf
                        ? `${optionText(etf)} — ${inList ? '직접 선택한 ETF' : '편입 불가'}`
                        : `${h.etfId} — 알 수 없는 ETF`}
                    </option>
                  )}
                  {INDEX_GROUPS.map((g) => (
                    <optgroup key={g} label={g}>
                      {choices.filter(({ c }) => c.group === g).map(({ c, r }) => {
                        const id = 'etfId' in r ? r.etfId : `index:${c.key}`;
                        const reason = 'reason' in r ? r.reason : used(r.etfId, i) ? '다른 행에서 선택됨' : null;
                        return (
                          <option key={c.key} value={id} disabled={reason !== null}>
                            {reason ? `${c.label} — ${reason}` : c.label}
                          </option>
                        );
                      })}
                    </optgroup>
                  ))}
                </select>
                {etf && isMapped && (
                  <span className="field-hint truncate">{`${optionText(etf)}`}</span>
                )}
                {advanced && (
                  <>
                    <label className="sr-only" htmlFor={`${sumId}-adv-${i}`}>
                      {`${name} ETF 직접 선택`}
                    </label>
                    <select
                      id={`${sumId}-adv-${i}`}
                      className="field-input"
                      value={h.etfId}
                      onChange={(e) => update(i, { etfId: e.target.value })}
                    >
                      {!inList && (
                        <option value={h.etfId}>
                          {etf ? `${optionText(etf)} — 편입 불가` : `${h.etfId} — 알 수 없는 ETF`}
                        </option>
                      )}
                      {allowed
                        .filter((e) => e.id === h.etfId || !used(e.id, i))
                        .map((e) => (
                          <option key={e.id} value={e.id}>
                            {optionText(e)}
                          </option>
                        ))}
                    </select>
                  </>
                )}
              </div>
              <NumberField
                label={`${name} 비중`}
                hideLabel
                kind="percent"
                step={0.1}
                min={0}
                max={100}
                value={h.weight}
                onChange={(v) => update(i, { weight: Math.max(0, Math.min(1, v)) })}
              />
              <button
                type="button"
                className="btn"
                aria-label={`${name} 제거`}
                onClick={() => onChange(holdings.filter((_, j) => j !== i))}
              >
                제거
              </button>
            </li>
          );
        })}
      </ul>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className="btn btn-sm"
            disabled={!addId}
            onClick={() => addId && onChange([...holdings, { etfId: addId, weight: 0 }])}
          >
            종목 추가
          </button>
          <button
            type="button"
            className="btn-text touch-target text-[0.8125rem]"
            aria-expanded={advanced}
            aria-controls={advId}
            onClick={() => setAdvanced((v) => !v)}
          >
            직접 선택(고급)
          </button>
        </div>
        <p className="text-[0.8125rem]" aria-live="polite">
          비중 합계 {(sum * 100).toFixed(1)}%{' '}
          <span className={sumOk ? 'text-[var(--text-secondary)]' : 'text-[var(--critical-text)]'}>
            {sumOk ? '' : '(100%가 아님)'}
          </span>
        </p>
      </div>
      <p id={advId} className="field-hint" hidden={!advanced}>
        직접 선택(고급): 각 종목 아래에서 개별 ETF를 고를 수 있습니다. 위험/안전 분류와 과세는 선택한 ETF 기준입니다.
      </p>
    </div>
  );
}
