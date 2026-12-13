import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { SimulationResult, YearSummary } from '../../engine';
import { formatKrw, formatWon } from '../../lib/format';
import { activeDot, ageTicks, axisTick, chartMargin, crosshair, ink, marks, seriesColor } from '../chartTheme';
import { ChartCard, tableClass, tdClass, thClass, type LegendItem } from './ChartCard';

type SeriesKey = 'base' | 'allTaxable' | 'noReinvest';

/** 3중 비교: 슬롯 1·2·3 고정 */
export const COMPARISON_SERIES: { key: SeriesKey; name: string; color: string }[] = [
  { key: 'base', name: '절세+재투자', color: seriesColor(1) },
  { key: 'allTaxable', name: '전액 일반', color: seriesColor(2) },
  { key: 'noReinvest', name: '배당 미재투자', color: seriesColor(3) },
];

interface Row { age: number; base: number; allTaxable?: number; noReinvest?: number }

interface Props {
  base: SimulationResult;
  allTaxable: SimulationResult;
  noReinvest: SimulationResult;
  retirementAge: number;
  showReal: boolean;
  empty: boolean;
}

export function buildComparisonRows(p: Pick<Props, 'base' | 'allTaxable' | 'noReinvest' | 'showReal'>): Row[] {
  const pick = (y: YearSummary | undefined) => (y ? (p.showReal ? y.afterTaxValueReal : y.afterTaxValue) : undefined);
  return p.base.years.map((y, i) => ({
    age: y.age,
    base: pick(y) as number,
    allTaxable: pick(p.allTaxable.years[i]),
    noReinvest: pick(p.noReinvest.years[i]),
  }));
}

const diffText = (v: number | undefined, base: number) => {
  if (v === undefined) return '';
  const d = v - base;
  return `${d > 0 ? '+' : ''}${formatKrw(d)}`;
};

function ComparisonTooltip({ row }: { row: Row | undefined }) {
  if (!row) return null;
  return (
    <div className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-[0.8125rem]">
      <p className="mb-1 text-[var(--text-secondary)]">{row.age}세</p>
      <ul className="flex flex-col gap-1">
        {COMPARISON_SERIES.map((s) => {
          const v = row[s.key];
          return (
            <li key={s.key} className="flex items-center gap-2">
              <svg width="12" height="4" aria-hidden="true">
                <line x1="1" y1="2" x2="11" y2="2" stroke={s.color} strokeWidth={s.key === 'base' ? 2 : 1.5} strokeLinecap="round" />
              </svg>
              <span className="font-semibold tabular-nums text-[var(--text-primary)]">
                {v === undefined ? '-' : formatWon(v)}
              </span>
              <span className="text-[var(--text-secondary)]">
                {s.name}
                {s.key !== 'base' && v !== undefined && ` (절세 대비 ${diffText(v, row.base)})`}
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export function ComparisonChart(props: Props) {
  const rows = props.empty ? [] : buildComparisonRows(props);
  const byAge = new Map(rows.map((r) => [r.age, r]));
  const legend: LegendItem[] = COMPARISON_SERIES.map((s) => ({ ...s, shape: 'line' as const }));
  const unit = props.showReal ? '실질(현재가치)' : '명목';
  return (
    <ChartCard
      title="세후 자산 3중 비교"
      subtitle={`나이별 세후 평가액, ${unit}. ‘전액 일반’은 같은 적립을 모두 일반계좌로 한 경우입니다.`}
      legend={legend}
      empty={props.empty || rows.length === 0}
      chart={
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={chartMargin}>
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
            <YAxis
              tick={axisTick}
              tickLine={false}
              axisLine={false}
              width={64}
              tickFormatter={(v: number) => formatKrw(v)}
            />
            <ReferenceLine
              x={props.retirementAge}
              stroke={ink.secondary}
              strokeWidth={marks.referenceLine.strokeWidth}
              strokeDasharray={marks.referenceLine.strokeDasharray}
              label={{ value: `은퇴 ${props.retirementAge}세`, position: 'top', fill: ink.secondary, fontSize: 12 }}
            />
            <Tooltip
              cursor={crosshair}
              content={({ active, label }) =>
                active ? <ComparisonTooltip row={byAge.get(Number(label))} /> : null
              }
            />
            {COMPARISON_SERIES.map((s) => (
              <Line
                key={s.key}
                dataKey={s.key}
                name={s.name}
                type="monotone"
                stroke={s.color}
                strokeWidth={s.key === 'base' ? marks.lineWidth : marks.compareLineWidth}
                strokeLinecap="round"
                strokeLinejoin="round"
                dot={false}
                activeDot={activeDot(s.color)}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      }
      table={
        <table className={tableClass}>
          <caption className="sr-only">나이별 세후 자산 3중 비교 ({unit})</caption>
          <thead>
            <tr>
              <th scope="col" className="text-left">나이</th>
              {COMPARISON_SERIES.map((s) => (
                <th key={s.key} scope="col" className={thClass}>{s.name}</th>
              ))}
              <th scope="col" className={thClass}>전액 일반 − 절세</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.age}>
                <th scope="row" className="whitespace-nowrap">{r.age}세{r.age === props.retirementAge ? ' (은퇴)' : ''}</th>
                {COMPARISON_SERIES.map((s) => (
                  <td key={s.key} className={tdClass}>{r[s.key] === undefined ? '-' : formatWon(r[s.key] as number)}</td>
                ))}
                <td className={tdClass}>{r.allTaxable === undefined ? '-' : formatWon(r.allTaxable - r.base)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    />
  );
}
