import { Area, AreaChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { Account, SimulationResult } from '../../engine';
import { formatKrw, formatWon } from '../../lib/format';
import { ageTicks, axisTick, chartMargin, crosshair, ink, marks, SERIES_SLOTS, seriesColor } from '../chartTheme';
import { ChartCard, tableClass, tdClass, thClass, type LegendItem } from './ChartCard';

interface SeriesDef { key: string; name: string; color: string; ids: string[] }

/**
 * 계좌 입력 순서대로 슬롯 1..N. 계좌는 자기 슬롯을 유지한다.
 * 8개를 넘으면 8번째부터는 “기타 계좌”로 합친다(새 색을 만들지 않는다).
 */
export function accountSeries(accounts: Account[]): SeriesDef[] {
  if (accounts.length <= SERIES_SLOTS) {
    return accounts.map((a, i) => ({ key: `s${i}`, name: a.label, color: seriesColor(i + 1), ids: [a.id] }));
  }
  const head = accounts.slice(0, SERIES_SLOTS - 1).map((a, i) => ({
    key: `s${i}`, name: a.label, color: seriesColor(i + 1), ids: [a.id],
  }));
  const rest = accounts.slice(SERIES_SLOTS - 1);
  return [...head, { key: 'other', name: `기타 계좌 ${rest.length}개`, color: seriesColor(SERIES_SLOTS), ids: rest.map((a) => a.id) }];
}

interface Props {
  result: SimulationResult;
  accounts: Account[];
  retirementAge: number;
  showReal: boolean;
  empty: boolean;
}

type Row = { age: number } & Record<string, number>;

function AccountTooltip({ row, series }: { row: Row | undefined; series: SeriesDef[] }) {
  if (!row) return null;
  const total = series.reduce((sum, s) => sum + (row[s.key] ?? 0), 0);
  return (
    <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-[0.8125rem]">
      <p className="mb-1 text-[var(--text-secondary)]">
        {row.age}세, 합계 <span className="font-semibold text-[var(--text-primary)]">{formatWon(total)}</span>
      </p>
      <ul className="flex flex-col gap-1">
        {[...series].reverse().map((s) => (
          <li key={s.key} className="flex items-center gap-2">
            <svg width="12" height="4" aria-hidden="true">
              <line x1="1" y1="2" x2="11" y2="2" stroke={s.color} strokeWidth="2" strokeLinecap="round" />
            </svg>
            <span className="font-semibold tabular-nums text-[var(--text-primary)]">{formatWon(row[s.key] ?? 0)}</span>
            <span className="text-[var(--text-secondary)]">{s.name}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function AccountAreaChart({ result, accounts, retirementAge, showReal, empty }: Props) {
  const series = accountSeries(accounts);
  const rows: Row[] = empty
    ? []
    : result.years.map((y) => {
        const row: Row = { age: y.age } as Row;
        for (const s of series) {
          const nominal = s.ids.reduce((sum, id) => sum + (y.byAccount[id] ?? 0), 0);
          row[s.key] = showReal ? nominal / y.priceIndex : nominal;
        }
        return row;
      });
  const byAge = new Map(rows.map((r) => [r.age, r]));
  const legend: LegendItem[] = series.map((s) => ({ key: s.key, name: s.name, color: s.color, shape: 'rect' }));
  const unit = showReal ? '실질(현재가치)' : '명목';
  return (
    <ChartCard
      title="계좌별 잔액 (절세+재투자)"
      subtitle={`연말 계좌 평가액(세전), ${unit}, 계좌별 누적`}
      legend={legend}
      empty={empty || rows.length === 0}
      chart={
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={rows} margin={chartMargin}>
            <CartesianGrid vertical={false} stroke={ink.grid} strokeWidth={1} />
            <XAxis
              dataKey="age"
              type="number"
              domain={['dataMin', 'dataMax']}
              allowDecimals={false}
              ticks={rows.length > 0 ? ageTicks(rows[0].age, rows[rows.length - 1].age) : undefined}
              tick={axisTick}
              tickLine={false}
              axisLine={{ stroke: ink.axis }}
              tickFormatter={(v: number) => `${v}세`}
            />
            <YAxis tick={axisTick} tickLine={false} axisLine={false} width={64} tickFormatter={(v: number) => formatKrw(v)} />
            <Tooltip
              cursor={crosshair}
              content={({ active, label }) => (active ? <AccountTooltip row={byAge.get(Number(label))} series={series} /> : null)}
            />
            {series.map((s) => (
              <Area
                key={s.key}
                dataKey={s.key}
                name={s.name}
                stackId="accounts"
                type="monotone"
                fill={s.color}
                fillOpacity={marks.areaFillOpacity}
                stroke={ink.surface}
                strokeWidth={marks.surfaceGap}
                activeDot={false}
                isAnimationActive={false}
              />
            ))}
            <ReferenceLine
              x={retirementAge}
              stroke={ink.secondary}
              strokeWidth={marks.referenceLine.strokeWidth}
              strokeDasharray={marks.referenceLine.strokeDasharray}
              label={{ value: `은퇴 ${retirementAge}세`, position: 'top', fill: ink.secondary, fontSize: 12 }}
            />
          </AreaChart>
        </ResponsiveContainer>
      }
      table={
        <table className={tableClass}>
          <caption className="sr-only">나이별 계좌 잔액 ({unit})</caption>
          <thead>
            <tr>
              <th scope="col" className="text-left">나이</th>
              {series.map((s) => (
                <th key={s.key} scope="col" className={thClass}>{s.name}</th>
              ))}
              <th scope="col" className={thClass}>합계</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.age}>
                <th scope="row" className="whitespace-nowrap">{r.age}세</th>
                {series.map((s) => (
                  <td key={s.key} className={tdClass}>{formatWon(r[s.key] ?? 0)}</td>
                ))}
                <td className={`${tdClass} font-semibold`}>{formatWon(series.reduce((sum, s) => sum + (r[s.key] ?? 0), 0))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    />
  );
}
