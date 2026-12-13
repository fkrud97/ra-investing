import { Fragment, useMemo, useState } from 'react';
import type { WithdrawalRow, WithdrawalTier } from '../../engine';
import { formatKrw, formatPct } from '../../lib/format';
import { useMaxWithdrawal, useSimStore, useSimulation } from '../../state/store';
import { LedgerStrip } from '../components/LedgerStrip';
import { NumberField } from '../components/NumberField';
import { PageHeader, SectionTitle } from '../components/PageHeader';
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
const GUIDE_STEPS = GUIDE.split(' → ');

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

  const totals = useMemo(() => {
    const byGroup = GROUPS.map((g) => {
      let gross = 0, tax = 0;
      for (const r of base.withdrawals) { const v = groupSum(r, g); gross += v.gross; tax += v.tax; }
      return { gross, tax };
    });
    return {
      byGroup,
      need: base.withdrawals.reduce((sum, r) => sum + r.needNet, 0),
      shortfall: base.withdrawals.reduce((sum, r) => sum + r.shortfall, 0),
    };
  }, [base.withdrawals]);

  const depletion = base.depletionAge;
  const maxRounded = Math.floor(maxWithdrawal / 10_000) * 10_000;
  return (
    <div className="flex flex-col gap-8">
      <PageHeader
        title="인출 계획"
        description="은퇴 후 매년 어느 계좌에서 얼마를 꺼내고 세금이 얼마인지 계산합니다. 표의 금액은 명목 기준입니다."
      />
      <ErrorList errors={[...validation.errors, ...base.errors]} />

      <section className="panel grid gap-x-8 gap-y-5 p-4 sm:p-5 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]" aria-label="인출 목표">
        <div className="flex flex-col gap-3">
          <NumberField
            label="목표 실질 월 인출액 (현재 가치, 세후)"
            value={scenario.options.targetMonthlyWithdrawalReal}
            suffix="원"
            step={10_000}
            min={0}
            onChange={(v) => setOptions({ targetMonthlyWithdrawalReal: Math.max(0, v) })}
          />
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setOptions({ targetMonthlyWithdrawalReal: maxRounded })}
            >
              최대 지속 가능액으로 설정
            </button>
            <span className="text-[0.8125rem] text-[var(--text-secondary)]">
              최대 지속 가능액 <span className="font-semibold text-[var(--text-primary)]">{formatKrw(maxRounded)}</span>/월
            </span>
          </div>
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <h3 className="text-[0.875rem] font-semibold">인출 순서</h3>
          <ol className="flex flex-wrap items-center gap-x-1.5 gap-y-1.5 text-[0.8125rem]">
            {GUIDE_STEPS.map((step, i) => (
              <li key={step} className="flex items-center gap-1.5">
                {i > 0 && <span aria-hidden="true" className="text-[var(--text-secondary)]">›</span>}
                <span className="rounded-md border border-[var(--border)] px-2 py-0.5">{step}</span>
              </li>
            ))}
          </ol>
          <p className="text-[0.8125rem] text-[var(--text-secondary)]">세금이 적은 재원부터 꺼내도록 이 순서로 인출합니다.</p>
        </div>
      </section>

      <LedgerStrip
        label="인출 요약"
        items={[
          {
            label: '고갈 나이',
            value: depletion === null ? '고갈 없음' : `${Number.isInteger(depletion) ? depletion : depletion.toFixed(1)}세`,
          },
          { label: '총 인출세금(명목)', value: formatKrw(kpi.tax) },
          { label: '평균 실효세율', value: kpi.rate === null ? null : formatPct(kpi.rate), secondary: 'Σ세금 / Σ총인출' },
        ]}
      />

      <section className="flex flex-col gap-3" aria-labelledby="withdrawal-table-title">
        <SectionTitle
          id="withdrawal-table-title"
          title="연도별 인출 내역"
          description="각 칸은 총인출(위)과 세금(아래), 명목 금액입니다. 나이 옆 단추로 계좌별 내역을 펼칩니다."
        />
        {base.withdrawals.length === 0 ? (
          <p className="panel px-4 py-6 text-[0.875rem] text-[var(--text-secondary)]">인출 내역이 없습니다.</p>
        ) : (
          <div className="panel max-h-[36rem] overflow-auto">
            <table className="data-table min-w-[60rem]">
              <thead>
                <tr>
                  <th scope="col">나이</th>
                  <th scope="col" className="num">필요액(세후)</th>
                  {GROUPS.map((g) => (
                    <th key={g.key} scope="col" className="num">{g.label}</th>
                  ))}
                  <th scope="col" className="num">부족액</th>
                </tr>
              </thead>
              <tbody>
                {base.withdrawals.map((row) => {
                  const expanded = open.has(row.year);
                  return (
                    <Fragment key={row.year}>
                      <tr>
                        <th scope="row" className="whitespace-nowrap">
                          <button
                            type="button"
                            aria-expanded={expanded}
                            aria-label={`${row.age}세 계좌별 내역 ${expanded ? '접기' : '펼치기'}`}
                            className="touch-target mr-1.5 inline-flex h-5 w-5 cursor-pointer items-center justify-center rounded text-[var(--text-secondary)] hover:bg-[var(--surface-muted)]"
                            onClick={() => toggle(row.year)}
                          >
                            <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true" className={expanded ? 'rotate-90' : ''}>
                              <path d="M3 1.5L7 5 3 8.5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                            </svg>
                          </button>
                          {Number.isInteger(row.age) ? row.age : row.age.toFixed(1)}세
                        </th>
                        <td className="num">{formatKrw(row.needNet)}</td>
                        {GROUPS.map((g) => {
                          const { gross, tax } = groupSum(row, g);
                          const detail = row.sources
                            .filter((s) => g.tiers.includes(s.tier))
                            .map((s) => `${accountLabel.get(s.accountId) ?? s.accountId}: ${formatKrw(s.gross)} (세금 ${formatKrw(s.tax)})`)
                            .join('\n');
                          return (
                            <td key={g.key} className="num" title={detail || undefined}>
                              {gross === 0 && tax === 0 ? (
                                <span className="text-[var(--text-secondary)]">—</span>
                              ) : (
                                <>
                                  {formatKrw(gross)}
                                  <div className="text-[0.75rem] text-[var(--text-secondary)]">{formatKrw(tax)}</div>
                                </>
                              )}
                            </td>
                          );
                        })}
                        <td className={`num ${row.shortfall > 0 ? 'font-semibold text-[var(--critical-text)]' : 'text-[var(--text-secondary)]'}`}>
                          {row.shortfall > 0 ? formatKrw(row.shortfall) : '—'}
                        </td>
                      </tr>
                      {expanded && (
                        <tr className="bg-[var(--surface-muted)]">
                          <td colSpan={GROUPS.length + 3} className="pl-10 text-[0.8125rem]">
                            {row.sources.length === 0 ? (
                              <span className="text-[var(--text-secondary)]">인출 없음</span>
                            ) : (
                              <ul className="flex flex-col gap-0.5">
                                {row.sources.map((s, i) => (
                                  <li key={i}>
                                    {accountLabel.get(s.accountId) ?? s.accountId}
                                    <span className="text-[var(--text-secondary)]"> ({TIER_LABEL[s.tier]})</span>: 총 {formatKrw(s.gross)}, 세금 {formatKrw(s.tax)}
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
                <tr className="total">
                  <th scope="row">합계</th>
                  <td className="num">{formatKrw(totals.need)}</td>
                  {GROUPS.map((g, i) => {
                    const t = totals.byGroup[i];
                    return (
                      <td key={g.key} className="num">
                        {t.gross === 0 && t.tax === 0 ? '—' : (
                          <>
                            {formatKrw(t.gross)}
                            <div className="text-[0.75rem] font-normal text-[var(--text-secondary)]">{formatKrw(t.tax)}</div>
                          </>
                        )}
                      </td>
                    );
                  })}
                  <td className={`num ${totals.shortfall > 0 ? 'text-[var(--critical-text)]' : ''}`}>
                    {totals.shortfall > 0 ? formatKrw(totals.shortfall) : '—'}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        )}
      </section>
      <WarningList warnings={base.warnings} />
    </div>
  );
}
