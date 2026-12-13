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
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-[0.8125rem] text-[var(--text-secondary)]" aria-label="범례">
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
    <section className="panel flex flex-col gap-4 p-4 sm:p-5">
      <header className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1">
        <div className="flex min-w-0 flex-col gap-0.5">
          <h3 className="text-[1.0625rem] font-semibold leading-snug">{title}</h3>
          {subtitle && <p className="text-[0.8125rem] text-[var(--text-secondary)]">{subtitle}</p>}
        </div>
        {!empty && (
          <button
            type="button"
            className="btn-text touch-target"
            aria-expanded={showTable}
            onClick={() => setShowTable((v) => !v)}
          >
            {showTable ? '표 닫기' : '표로 보기'}
          </button>
        )}
      </header>
      {empty ? (
        <div className="flex h-72 items-center justify-center rounded-md border border-dashed border-[var(--border-strong)] px-4 text-center text-[0.875rem] text-[var(--text-secondary)]">
          입력 오류를 고치면 차트가 표시됩니다
        </div>
      ) : (
        <>
          <ChartLegend items={legend} />
          <div className="h-72 w-full">{chart}</div>
          {showTable && <div className="max-h-80 overflow-auto rounded-md border border-[var(--border)]">{table}</div>}
        </>
      )}
    </section>
  );
}

/** 표 공통 클래스(index.css의 .data-table). 숫자 칸은 오른쪽 정렬. */
export const tableClass = 'data-table';
export const thClass = 'num';
export const tdClass = 'num';
