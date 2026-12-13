import { useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { distributionCalendar, type AccountKind, type Etf } from '../../engine';
import { formatKrw, formatWon } from '../../lib/format';
import { hostOf, safeHref } from '../../lib/links';
import { KIND_LABELS, KIND_ORDER } from '../../lib/accountDefaults';
import { useEtfContext, useSimStore } from '../../state/store';
import { axisTick, chartMargin, ink, seriesColor } from '../chartTheme';
import { ChartCard, tableClass, tdClass, thClass, type LegendItem } from '../components/ChartCard';
import { NumberField } from '../components/NumberField';

const DEFAULT_AMOUNT = 10_000_000;
const MONTHS = Array.from({ length: 12 }, (_, i) => i + 1);

const isVerified = (e: Etf) => e.distributionSchedule?.verified ?? false;

function CalendarGrid({ etfs }: { etfs: Etf[] }) {
  return (
    <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
      <h3 className="mb-1 text-base font-semibold">분배 월 달력</h3>
      <p className="mb-2 text-xs text-[var(--text-secondary)]">
        ● 확인된 일정 · ◌(점선) 미확인 일정(추정). 칸에 마우스를 올리면 기준일·지급일 규칙을 볼 수 있습니다.
      </p>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-xs" aria-label="ETF별 분배 월 달력">
          <thead>
            <tr>
              <th scope="col" className={`${thClass} text-left`}>ETF</th>
              {MONTHS.map((m) => <th key={m} scope="col" className={`${thClass} text-center`}>{m}월</th>)}
              <th scope="col" className={`${thClass} text-left`}>출처</th>
            </tr>
          </thead>
          <tbody>
            {etfs.map((e) => {
              const verified = isVerified(e);
              const sched = e.distributionSchedule;
              const paid = new Set(distributionCalendar(e, 1, []).filter((c) => c.gross > 0).map((c) => c.month));
              const tip = sched
                ? `기준일: ${sched.recordDayRule}\n지급일: ${sched.payDayRule}\n기준일자: ${sched.asOf}${verified ? '' : '\n(미확인)'}`
                : '일정 정보 없음 (미확인)';
              return (
                <tr key={e.id}>
                  <th scope="row" className={`${tdClass} whitespace-nowrap text-left font-normal`} title={tip}>
                    <span>{e.name}</span>
                    {!verified && (
                      <span className="ml-1 rounded border border-dashed border-[var(--border)] px-1 text-[10px] text-[var(--text-secondary)]">
                        미확인
                      </span>
                    )}
                  </th>
                  {MONTHS.map((m) => (
                    <td key={m} className={`${tdClass} text-center`} title={paid.has(m) ? tip : undefined}>
                      {paid.has(m) && (
                        <span
                          aria-label={`${m}월 분배${verified ? '' : ' (미확인)'}`}
                          className={`inline-block h-3 w-3 rounded-full ${
                            verified ? 'bg-[var(--accent)]' : 'border-2 border-dashed border-[var(--accent)] opacity-70'
                          }`}
                        />
                      )}
                    </td>
                  ))}
                  <td className={`${tdClass} text-left`}>
                    {(sched?.sources ?? []).map((u) =>
                      safeHref(u) ? (
                        <a key={u} href={u} target="_blank" rel="noopener noreferrer" className="mr-2 text-[var(--accent)] underline">
                          {hostOf(u)}
                        </a>
                      ) : null,
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function DividendCalendarTab() {
  const scenario = useSimStore((s) => s.scenario);
  const { etfs } = useEtfContext();
  const rows = useMemo(
    () => [...etfs.values()].filter((e) => e.distributionFreq !== 'none' && !e.isTR),
    [etfs],
  );

  const heldAmount = (id: string) =>
    scenario.accounts.reduce(
      (sum, a) => sum + a.holdings.filter((h) => h.etfId === id).reduce((s, h) => s + a.initialBalance * h.weight, 0),
      0,
    );

  const [pickedId, setPickedId] = useState<string | null>(null);
  const [override, setOverride] = useState<number | null>(null);
  const selected =
    rows.find((e) => e.id === pickedId) ?? rows.find((e) => heldAmount(e.id) > 0) ?? rows[0];
  const held = selected ? heldAmount(selected.id) : 0;
  const amount = override ?? (held > 0 ? held : DEFAULT_AMOUNT);

  const cells = useMemo(
    () => (selected ? distributionCalendar(selected, amount, KIND_ORDER) : []),
    [selected, amount],
  );
  const kinds: AccountKind[] = cells.length > 0 ? KIND_ORDER.filter((k) => k in cells[0].netByKind) : [];
  const netOf = (k: AccountKind, i: number) => cells[i].netByKind[k] ?? 0;
  const yearNet = (k: AccountKind) => cells.reduce((s, c) => s + (c.netByKind[k] ?? 0), 0);
  const yearGross = cells.reduce((s, c) => s + c.gross, 0);

  const chartRows = cells.map((c) => ({
    month: `${c.month}월`,
    ...Object.fromEntries(kinds.map((k) => [k, c.netByKind[k] ?? 0])),
  }));
  const colorOf = (k: AccountKind) => seriesColor(KIND_ORDER.indexOf(k) + 1);
  const legend: LegendItem[] = kinds.map((k) => ({ key: k, name: KIND_LABELS[k], color: colorOf(k), shape: 'rect' }));

  return (
    <div className="flex flex-col gap-4">
      <h2 className="text-lg font-semibold">배당 캘린더</h2>
      <p className="text-xs text-[var(--text-secondary)]">
        가격 변동이 없다고 가정한 월별 분배금입니다. 세후 = 분배금 − 계좌별 분배소득 원천징수(ISA·연금계좌는 인출 시 과세).
      </p>

      {rows.length === 0 ? (
        <p className="text-sm text-[var(--text-secondary)]">분배형 ETF가 없습니다.</p>
      ) : (
        <>
          <CalendarGrid etfs={rows} />

          <section className="flex flex-col gap-3 rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
            <h3 className="text-base font-semibold">계좌별 월 세후 수령액</h3>
            <div className="grid max-w-xl grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="flex flex-col gap-1">
                <label htmlFor="cal-etf" className="text-xs text-[var(--text-secondary)]">ETF</label>
                <select
                  id="cal-etf"
                  className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm"
                  value={selected.id}
                  onChange={(e) => { setPickedId(e.target.value); setOverride(null); }}
                >
                  {rows.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}
                </select>
              </div>
              <NumberField
                label="투자 금액(원)"
                value={amount}
                onChange={setOverride}
                min={0}
                step={1_000_000}
                suffix="원"
                hint={held > 0 && override === null ? '기본값: 시나리오 내 보유 금액 합(초기잔액 기준)' : undefined}
              />
            </div>

            <div className="overflow-x-auto">
              <table className={tableClass} aria-label="계좌별 월 세후 수령액">
                <caption className="sr-only">{selected.name} {formatWon(amount)} 계좌별 월 세후 수령액</caption>
                <thead>
                  <tr>
                    <th scope="col" className={`${thClass} text-left`}>계좌</th>
                    {MONTHS.map((m) => <th key={m} scope="col" className={thClass}>{m}월</th>)}
                    <th scope="col" className={thClass}>연 합계</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row" className={`${tdClass} text-left font-normal`}>세전(분배금)</th>
                    {cells.map((c) => <td key={c.month} className={tdClass}>{c.gross > 0 ? formatWon(c.gross) : '-'}</td>)}
                    <td className={`${tdClass} font-semibold`}>{formatWon(yearGross)}</td>
                  </tr>
                  {kinds.map((k) => (
                    <tr key={k}>
                      <th scope="row" className={`${tdClass} text-left font-normal`}>{KIND_LABELS[k]}</th>
                      {cells.map((c, i) => <td key={c.month} className={tdClass}>{c.gross > 0 ? formatWon(netOf(k, i)) : '-'}</td>)}
                      <td className={`${tdClass} font-semibold`}>{formatWon(yearNet(k))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <ChartCard
            title="월별 세후 수령액 (계좌별)"
            subtitle={`${selected.name} · ${formatWon(amount)} 기준`}
            legend={legend}
            empty={cells.every((c) => c.gross === 0)}
            chart={
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartRows} margin={chartMargin}>
                  <CartesianGrid vertical={false} stroke={ink.grid} strokeWidth={1} />
                  <XAxis dataKey="month" tick={axisTick} tickLine={false} axisLine={{ stroke: ink.axis }} />
                  <YAxis tick={axisTick} tickLine={false} axisLine={false} width={64} tickFormatter={(v: number) => formatKrw(v)} />
                  <Tooltip
                    cursor={{ fill: 'var(--grid)', opacity: 0.4 }}
                    formatter={(v, name) => [formatWon(Number(v)), String(name)]}
                    contentStyle={{ background: ink.surface, border: '1px solid var(--border)', color: ink.primary, fontSize: 12 }}
                  />
                  {kinds.map((k) => (
                    <Bar key={k} dataKey={k} name={KIND_LABELS[k]} fill={colorOf(k)} isAnimationActive={false} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            }
            table={<p className="p-3 text-xs text-[var(--text-secondary)]">위의 ‘계좌별 월 세후 수령액’ 표와 같은 데이터입니다.</p>}
          />
        </>
      )}
    </div>
  );
}
