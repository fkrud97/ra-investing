import { Fragment, useMemo, useState } from 'react';
import type { WithdrawalRow, WithdrawalTier } from '../../engine';
import { formatKrw, formatPct } from '../../lib/format';
import { useMaxWithdrawal, useSimStore, useSimulation } from '../../state/store';
import { KpiCard } from '../components/KpiCard';
import { NumberField } from '../components/NumberField';
import { ErrorList, WarningList } from '../components/WarningList';

interface TierGroup { key: string; label: string; tiers: WithdrawalTier[] }

const GROUPS: TierGroup[] = [
  { key: 'b1', label: '연금 ①과세제외', tiers: ['bucket1'] },
  { key: 'b2', label: '연금 ② 퇴직소득', tiers: ['bucket2'] },
  { key: 'b3', label: '연금 ③ 연금소득', tiers: ['bucket3'] },
  { key: 'b3x', label: '연금 ③ 1,500만 초과', tiers: ['bucket3Excess'] },
  { key: 'over', label: '한도 초과', tiers: ['overLimit'] },
  { key: 'tax', label: '일반·해외직투', tiers: ['taxable_kr', 'taxable_us'] },
  { key: 'cash', label: '현금', tiers: ['cash'] },
];

const TIER_LABEL: Record<WithdrawalTier, string> = {
  bucket1: '연금 ①과세제외', bucket2: '연금 ② 퇴직소득', bucket3: '연금 ③ 연금소득',
  bucket3Excess: '연금 ③ 1,500만 초과', overLimit: '한도 초과', taxable_kr: '일반계좌',
  taxable_us: '해외직투', cash: '현금',
};

function groupSum(row: WithdrawalRow, g: TierGroup) {
  let gross = 0, tax = 0;
  for (const s of row.sources) if (g.tiers.includes(s.tier)) { gross += s.gross; tax += s.tax; }
  return { gross, tax };
}

const GUIDE =
  '①세액공제 안 받은 원금 → ②퇴직금 재원(퇴직소득세 30~50% 감면) → ③연 1,500만 원까지 연금소득세 3.3~5.5% → 해외직투 250만 공제 → 일반계좌 → 1,500만 초과분(16.5%)';

export function WithdrawalTab() {
  const scenario = useSimStore((s) => s.scenario);
  const setOptions = useSimStore((s) => s.setOptions);
  const { result, validation } = useSimulation();
  const maxWithdrawal = useMaxWithdrawal();
  const base = result.base;
  const [open, setOpen] = useState<Set<number>>(new Set());
  const accountLabel = useMemo(
    () => new Map(scenario.accounts.map((a) => [a.id, a.label])), [scenario.accounts],
  );

  const kpi = useMemo(() => {
    let tax = 0, gross = 0;
    for (const r of base.withdrawals) for (const s of r.sources) { tax += s.tax; gross += s.gross; }
    return { tax, rate: gross > 0 ? tax / gross : null };
  }, [base.withdrawals]);

  const toggle = (year: number) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(year)) next.delete(year); else next.add(year);
      return next;
    });

  const depletion = base.depletionAge;
  return (
    <div className="flex flex-col gap-4">
      <ErrorList errors={[...validation.errors, ...base.errors]} />
      <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
        <h2 className="mb-3 text-lg font-semibold">인출 계획</h2>
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-64">
            <NumberField
              label="목표 실질 월 인출액 (현재 가치, 세후)"
              value={scenario.options.targetMonthlyWithdrawalReal}
              suffix="원"
              step={10_000}
              min={0}
              onChange={(v) => setOptions({ targetMonthlyWithdrawalReal: Math.max(0, v) })}
            />
          </div>
          <button
            type="button"
            className="rounded-md bg-[var(--accent)] px-3 py-1.5 text-sm font-medium text-white"
            onClick={() =>
              setOptions({ targetMonthlyWithdrawalReal: Math.floor(maxWithdrawal / 10_000) * 10_000 })
            }
          >
            최대 지속 가능액으로 설정
          </button>
          <span className="text-sm text-[var(--text-secondary)]">
            최대 지속 가능액: {formatKrw(Math.floor(maxWithdrawal / 10_000) * 10_000)}/월
          </span>
        </div>
        <p className="mt-3 text-sm text-[var(--text-secondary)]">
          <strong className="text-[var(--text-primary)]">인출 순서:</strong> {GUIDE}
        </p>
      </section>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <KpiCard
          label="고갈 나이"
          value={depletion === null ? '고갈 없음' : `${Number.isInteger(depletion) ? depletion : depletion.toFixed(1)}세`}
        />
        <KpiCard label="총 인출세금(명목)" value={formatKrw(kpi.tax)} />
        <KpiCard label="평균 실효세율" value={kpi.rate === null ? null : formatPct(kpi.rate)} secondary="Σ세금 / Σ총인출" />
      </div>

      <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)]">
        <h3 className="px-4 pt-4 text-base font-semibold">연도별 인출 내역</h3>
        <p className="px-4 pb-2 text-xs text-[var(--text-secondary)]">
          각 칸: 총인출(위) / 세금(아래), 명목 금액. 행을 펼치면 계좌별 내역을 볼 수 있습니다.
        </p>
        {base.withdrawals.length === 0 ? (
          <p className="px-4 pb-4 text-sm text-[var(--text-secondary)]">인출 내역이 없습니다.</p>
        ) : (
          <div className="max-h-[32rem] overflow-auto">
            <table className="w-full min-w-[56rem] border-collapse text-right text-sm tabular-nums">
              <thead className="sticky top-0 z-10 bg-[var(--surface)] shadow-[0_1px_0_var(--border)]">
                <tr className="text-xs text-[var(--text-secondary)]">
                  <th scope="col" className="px-2 py-2 text-left">나이</th>
                  <th scope="col" className="px-2 py-2">필요액(세후)</th>
                  {GROUPS.map((g) => (
                    <th key={g.key} scope="col" className="px-2 py-2">{g.label}</th>
                  ))}
                  <th scope="col" className="px-2 py-2">부족액</th>
                </tr>
              </thead>
              <tbody>
                {base.withdrawals.map((row) => {
                  const expanded = open.has(row.year);
                  return (
                    <Fragment key={row.year}>
                      <tr className="border-t border-[var(--border)]">
                        <th scope="row" className="px-2 py-1.5 text-left font-normal">
                          <button
                            type="button"
                            aria-expanded={expanded}
                            aria-label={`${row.age}세 계좌별 내역 ${expanded ? '접기' : '펼치기'}`}
                            className="mr-1 text-[var(--text-secondary)]"
                            onClick={() => toggle(row.year)}
                          >
                            {expanded ? '▾' : '▸'}
                          </button>
                          {Number.isInteger(row.age) ? row.age : row.age.toFixed(1)}세
                        </th>
                        <td className="px-2 py-1.5">{formatKrw(row.needNet)}</td>
                        {GROUPS.map((g) => {
                          const { gross, tax } = groupSum(row, g);
                          const detail = row.sources
                            .filter((s) => g.tiers.includes(s.tier))
                            .map((s) => `${accountLabel.get(s.accountId) ?? s.accountId}: ${formatKrw(s.gross)} (세금 ${formatKrw(s.tax)})`)
                            .join('\n');
                          return (
                            <td key={g.key} className="px-2 py-1.5" title={detail || undefined}>
                              {gross === 0 && tax === 0 ? (
                                <span className="text-[var(--text-secondary)]">—</span>
                              ) : (
                                <>
                                  {formatKrw(gross)}
                                  <div className="text-xs text-[var(--text-secondary)]">{formatKrw(tax)}</div>
                                </>
                              )}
                            </td>
                          );
                        })}
                        <td className={`px-2 py-1.5 ${row.shortfall > 0 ? 'font-semibold text-[var(--critical-text)]' : ''}`}>
                          {row.shortfall > 0 ? formatKrw(row.shortfall) : '—'}
                        </td>
                      </tr>
                      {expanded && (
                        <tr className="bg-[var(--page)]">
                          <td colSpan={GROUPS.length + 3} className="px-4 py-2 text-left text-xs text-[var(--text-secondary)]">
                            {row.sources.length === 0 ? '인출 없음' : (
                              <ul className="flex flex-col gap-0.5">
                                {row.sources.map((s, i) => (
                                  <li key={i}>
                                    {accountLabel.get(s.accountId) ?? s.accountId} · {TIER_LABEL[s.tier]}: 총 {formatKrw(s.gross)}, 세금 {formatKrw(s.tax)}
                                  </li>
                                ))}
                              </ul>
                            )}
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
      <WarningList warnings={base.warnings} />
    </div>
  );
}
