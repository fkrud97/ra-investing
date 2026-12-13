import { useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { distributionCalendar, type AccountKind, type Etf } from '../../engine';
import { formatKrw, formatWon } from '../../lib/format';
import { hostOf, safeHref } from '../../lib/links';
import { KIND_LABELS, KIND_ORDER } from '../../lib/accountDefaults';
import { useEtfContext, useSimStore } from '../../state/store';
import { axisTick, chartMargin, ink, seriesColor } from '../chartTheme';
import { ChartCard, type LegendItem } from '../components/ChartCard';
import { NumberField } from '../components/NumberField';
import { PageHeader, SectionTitle } from '../components/PageHeader';

const DEFAULT_AMOUNT = 10_000_000;
const MONTHS = Array.from({ length: 12 }, (_, i) => i + 1);

const isVerified = (e: Etf) => e.distributionSchedule?.verified ?? false;

function Dot({ verified }: { verified: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block h-3 w-3 rounded-full align-middle ${
        verified ? 'bg-[var(--accent)]' : 'border-[1.5px] border-dashed border-[var(--accent)]'
      }`}
    />
  );
}

function CalendarGrid({ etfs }: { etfs: Etf[] }) {
  return (
    <section className="flex flex-col gap-3" aria-labelledby="cal-grid-title">
      <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
        <SectionTitle
          id="cal-grid-title"
          title="분배 월 달력"
          description="ETF 이름이나 칸에 마우스를 올리면 기준일·지급일 규칙을 볼 수 있습니다."
        />
        <ul className="flex flex-wrap gap-x-4 gap-y-1 text-[0.8125rem] text-[var(--text-secondary)]" aria-label="범례">
          <li className="flex items-center gap-1.5"><Dot verified /> 확인된 일정</li>
          <li className="flex items-center gap-1.5"><Dot verified={false} /> 미확인 일정(추정)</li>
        </ul>
      </div>
      <div className="panel overflow-x-auto">
        <table className="data-table min-w-[52rem]" aria-label="ETF별 분배 월 달력">
          <thead>
            <tr>
              <th scope="col" className="sticky left-0 z-[3] border-r border-[var(--border)]">ETF</th>
              {MONTHS.map((m) => <th key={m} scope="col" className="w-10 px-1 text-center">{m}월</th>)}
              <th scope="col">출처</th>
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
                  <th
                    scope="row"
                    className="sticky left-0 z-[1] max-w-[11rem] border-r border-[var(--border)] bg-[var(--surface)] sm:max-w-none sm:whitespace-nowrap"
                    title={tip}
                  >
                    <span className="flex flex-wrap items-center gap-1.5">
                      <span>{e.name}</span>
                      {!verified && <span className="badge badge-warn">미확인</span>}
                    </span>
                  </th>
                  {MONTHS.map((m) => (
                    <td key={m} className="px-1 text-center align-middle" title={paid.has(m) ? tip : undefined}>
                      {paid.has(m) && (
                        <span role="img" aria-label={`${m}월 분배${verified ? '' : ' (미확인)'}`} className="inline-flex">
                          <Dot verified={verified} />
                        </span>
                      )}
                    </td>
                  ))}
                  <td className="whitespace-nowrap">
                    <span className="flex flex-wrap gap-x-3">
                      {(sched?.sources ?? []).map((u) =>
                        safeHref(u) ? (
                          <a key={u} href={u} target="_blank" rel="noopener noreferrer" className="underline">
                            {hostOf(u)}
                          </a>
                        ) : null,
                      )}
                    </span>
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
    <div className="flex flex-col gap-8">
      <PageHeader
        title="배당 캘린더"
        description="가격 변동이 없다고 가정한 월별 분배금입니다. 세후 = 분배금 − 계좌별 분배소득 원천징수(ISA·연금계좌는 인출 시 과세)."
      />

      {rows.length === 0 ? (
        <p className="text-[0.875rem] text-[var(--text-secondary)]">분배형 ETF가 없습니다.</p>
      ) : (
        <>
          <CalendarGrid etfs={rows} />

          <section className="flex flex-col gap-3" aria-labelledby="cal-net-title">
            <SectionTitle
              id="cal-net-title"
              title="계좌별 월 세후 수령액"
              description="ETF와 투자 금액을 고르면 같은 분배금을 계좌 종류별로 받았을 때의 세후 금액을 보여 줍니다."
            />
            <div className="grid max-w-xl grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="flex min-w-0 flex-col gap-1">
                <label htmlFor="cal-etf" className="field-label">ETF</label>
                <select
                  id="cal-etf"
                  className="field-input"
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

            <div className="panel overflow-x-auto">
              <table className="data-table min-w-[60rem]" aria-label="계좌별 월 세후 수령액">
                <caption className="sr-only">{selected.name} {formatWon(amount)} 계좌별 월 세후 수령액</caption>
                <thead>
                  <tr>
                    <th scope="col" className="sticky left-0 z-[3] border-r border-[var(--border)]">계좌</th>
                    {MONTHS.map((m) => <th key={m} scope="col" className="num">{m}월</th>)}
                    <th scope="col" className="num border-l border-[var(--border)]">연 합계</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row" className="sticky left-0 z-[1] whitespace-nowrap border-r border-[var(--border)] bg-[var(--surface)]">세전(분배금)</th>
                    {cells.map((c) => <td key={c.month} className="num">{c.gross > 0 ? formatWon(c.gross) : <span className="text-[var(--text-secondary)]">-</span>}</td>)}
                    <td className="num border-l border-[var(--border)] font-semibold">{formatWon(yearGross)}</td>
                  </tr>
                  {kinds.map((k) => (
                    <tr key={k}>
                      <th scope="row" className="sticky left-0 z-[1] whitespace-nowrap border-r border-[var(--border)] bg-[var(--surface)]">{KIND_LABELS[k]}</th>
                      {cells.map((c, i) => <td key={c.month} className="num">{c.gross > 0 ? formatWon(netOf(k, i)) : <span className="text-[var(--text-secondary)]">-</span>}</td>)}
                      <td className="num border-l border-[var(--border)] font-semibold">{formatWon(yearNet(k))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <ChartCard
            title="월별 세후 수령액 (계좌별)"
            subtitle={`${selected.name}, ${formatWon(amount)} 기준`}
            legend={legend}
            empty={cells.every((c) => c.gross === 0)}
            chart={
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartRows} margin={chartMargin}>
                  <CartesianGrid vertical={false} stroke={ink.grid} strokeWidth={1} />
                  <XAxis dataKey="month" tick={axisTick} tickLine={false} axisLine={{ stroke: ink.axis }} />
                  <YAxis tick={axisTick} tickLine={false} axisLine={false} width={64} tickFormatter={(v: number) => formatKrw(v)} />
                  <Tooltip
                    cursor={{ fill: 'var(--grid)', opacity: 0.5 }}
                    formatter={(v, name) => [formatWon(Number(v)), String(name)]}
                    contentStyle={{ background: ink.surface, border: '1px solid var(--border)', borderRadius: 6, color: ink.primary, fontSize: 13, fontVariantNumeric: 'tabular-nums' }}
                    labelStyle={{ color: ink.secondary }}
                    itemStyle={{ color: ink.primary }}
                  />
                  {kinds.map((k) => (
                    <Bar key={k} dataKey={k} name={KIND_LABELS[k]} fill={colorOf(k)} isAnimationActive={false} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            }
            table={<p className="p-3 text-[0.8125rem] text-[var(--text-secondary)]">위의 ‘계좌별 월 세후 수령액’ 표와 같은 데이터입니다.</p>}
          />
        </>
      )}
    </div>
  );
}
