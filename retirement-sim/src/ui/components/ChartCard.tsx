import { useState, type ReactNode } from 'react';

export interface LegendItem {
  key: string;
  name: string;
  color: string;
  shape: 'line' | 'rect';
}

/** HTML 범례: 색은 옆의 표식이 담당하고 이름은 텍스트 색. */
export function ChartLegend({ items }: { items: LegendItem[] }) {
  if (items.length < 2) return null;
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-[var(--text-secondary)]" aria-label="범례">
      {items.map((it) => (
        <li key={it.key} className="flex items-center gap-1.5">
          <svg width="16" height="10" aria-hidden="true">
            {it.shape === 'line' ? (
              <line x1="1" y1="5" x2="15" y2="5" stroke={it.color} strokeWidth="2" strokeLinecap="round" />
            ) : (
              <rect x="2" y="1" width="12" height="8" rx="2" fill={it.color} />
            )}
          </svg>
          {it.name}
        </li>
      ))}
    </ul>
  );
}

interface Props {
  title: string;
  subtitle?: string;
  legend: LegendItem[];
  /** 데이터가 없으면 빈 자리표시를 그린다 */
  empty: boolean;
  chart: ReactNode;
  table: ReactNode;
}

/** 차트 카드: 제목 · 범례 · 차트 · “표로 보기” 토글(같은 데이터의 표). */
export function ChartCard({ title, subtitle, legend, empty, chart, table }: Props) {
  const [showTable, setShowTable] = useState(false);
  return (
    <section className="flex flex-col gap-3 rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
      <header className="flex flex-col gap-1">
        <h3 className="text-base font-semibold">{title}</h3>
        {subtitle && <p className="text-xs text-[var(--text-secondary)]">{subtitle}</p>}
      </header>
      {empty ? (
        <div className="flex h-72 items-center justify-center rounded-md border border-dashed border-[var(--border)] text-sm text-[var(--text-secondary)]">
          입력 오류를 고치면 차트가 표시됩니다
        </div>
      ) : (
        <>
          <ChartLegend items={legend} />
          <div className="h-72 w-full">{chart}</div>
          <div>
            <button
              type="button"
              className="text-sm text-[var(--accent)] underline-offset-2 hover:underline"
              aria-expanded={showTable}
              onClick={() => setShowTable((v) => !v)}
            >
              {showTable ? '표 닫기' : '표로 보기'}
            </button>
          </div>
          {showTable && <div className="max-h-80 overflow-auto rounded-md border border-[var(--border)]">{table}</div>}
        </>
      )}
    </section>
  );
}

export const tableClass = 'w-full border-collapse text-right text-xs tabular-nums';
export const thClass = 'sticky top-0 bg-[var(--surface)] px-2 py-1.5 font-medium text-[var(--text-secondary)] border-b border-[var(--border)]';
export const tdClass = 'px-2 py-1 border-b border-[var(--border)]';
