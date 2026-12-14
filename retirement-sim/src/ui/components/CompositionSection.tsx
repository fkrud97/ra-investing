import { Fragment, useId, useState } from 'react';
import { Cell, Pie, PieChart } from 'recharts';
import type { Account, Etf } from '../../engine';
import { buildComposition, type Slice } from '../../lib/composition';
import { formatKrw, formatPct } from '../../lib/format';
import { ink } from '../chartTheme';
import { tableClass } from './ChartCard';

function Donut({ slices, size }: { slices: Slice[]; size: number }) {
  return (
    <div aria-hidden="true" className="shrink-0" style={{ width: size, height: size }}>
      <PieChart width={size} height={size} margin={{ top: 0, right: 0, bottom: 0, left: 0 }}>
        <Pie
          data={slices}
          dataKey="value"
          nameKey="label"
          innerRadius="62%"
          outerRadius="100%"
          startAngle={90}
          endAngle={-270}
          stroke={ink.surface}
          strokeWidth={2}
          isAnimationActive={false}
        >
          {slices.map((s) => (
            <Cell key={s.label} fill={s.color} />
          ))}
        </Pie>
      </PieChart>
    </div>
  );
}

function Legend({ slices }: { slices: Slice[] }) {
  return (
    <ul aria-label="범례" className="flex min-w-0 max-w-[17rem] flex-col gap-1 text-[0.8125rem] leading-snug">
      {slices.map((s) => (
        <li key={s.label} className="grid grid-cols-[10px_minmax(0,1fr)_auto] items-baseline gap-x-2">
          <svg width="10" height="10" aria-hidden="true" className="translate-y-px">
            <rect width="10" height="10" rx="2" fill={s.color} />
          </svg>
          <span className="min-w-0 [overflow-wrap:anywhere] text-[var(--text-secondary)]">{s.label}</span>
          <span className="text-right font-medium tabular-nums">{formatPct(s.share)}</span>
        </li>
      ))}
    </ul>
  );
}

function Figure({ name, title, caption, slices, size, center }: {
  name: string; title: string; caption?: string; slices: Slice[]; size: number; center?: string;
}) {
  return (
    <figure aria-label={name} className="m-0 flex min-w-0 flex-col gap-2">
      <figcaption className="flex flex-col gap-0.5">
        <span className="text-[0.875rem] font-semibold">{title}</span>
        {caption && <span className="text-[0.8125rem] text-[var(--text-secondary)]">{caption}</span>}
      </figcaption>
      {slices.length === 0 ? (
        <p className="text-[0.8125rem] text-[var(--text-secondary)]">보유 종목 없음(현금)</p>
      ) : (
        <div className="flex items-center gap-4">
          <div className="relative">
            <Donut slices={slices} size={size} />
            {center && (
              <span className="pointer-events-none absolute inset-0 flex items-center justify-center text-[0.875rem] font-semibold tabular-nums">
                {center}
              </span>
            )}
          </div>
          <div className="min-w-0 flex-1">
            <Legend slices={slices} />
          </div>
        </div>
      )}
    </figure>
  );
}

/** 계좌·포트폴리오 탭: 전체(가중)·계좌별 보유 비중 도넛 + 표 보기. */
export function CompositionSection({ accounts, etfs }: { accounts: Account[]; etfs: Map<string, Etf> }) {
  const [showTable, setShowTable] = useState(false);
  const titleId = useId();
  const tableId = useId();
  const c = buildComposition(accounts, etfs);
  const { overall } = c;
  const caption =
    overall.basis === 'balance'
      ? '현재 초기 잔액 × 보유 비중으로 가중'
      : overall.basis === 'contribution'
        ? '모든 계좌의 초기 잔액이 0원이라 월 적립액으로 가중'
        : '잔액과 적립액이 모두 0원이라 표시할 비중이 없습니다';
  const total = overall.slices.reduce((s, x) => s + x.value, 0);
  if (accounts.length === 0) return null;
  return (
    <section aria-labelledby={titleId} className="panel flex flex-col gap-5 p-4 sm:p-5">
      <header className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1">
        <div className="flex min-w-0 flex-col gap-0.5">
          <h3 id={titleId} className="text-[1.0625rem] font-semibold leading-snug">포트폴리오 구성</h3>
          <p className="text-[0.8125rem] text-[var(--text-secondary)]">
            저장된 계좌 기준. 같은 지수는 같은 색입니다(대표 지수가 아니면 ETF 이름).
          </p>
        </div>
        <button
          type="button"
          className="btn-text touch-target"
          aria-expanded={showTable}
          aria-controls={tableId}
          onClick={() => setShowTable((v) => !v)}
        >
          {showTable ? '표 닫기' : '표로 보기'}
        </button>
      </header>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)] lg:gap-8">
        <Figure
          name="전체 포트폴리오"
          title="전체"
          caption={caption}
          slices={overall.slices}
          size={148}
          center={overall.basis === 'none' ? undefined : `${formatKrw(total)}${overall.basis === 'contribution' ? '/월' : ''}`}
        />
        <div className="grid gap-x-6 gap-y-5 border-t border-[var(--border)] pt-5 sm:grid-cols-2 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-8 2xl:grid-cols-3">
          {c.accounts.map((a) => (
            <Figure key={a.id} name={a.label} title={a.label} slices={a.slices} size={96} />
          ))}
        </div>
      </div>

      <div id={tableId} hidden={!showTable}>
        {showTable && (
          <div className="max-h-96 overflow-auto rounded-md border border-[var(--border)]">
            <table className={tableClass}>
              <caption className="sr-only">계좌별·전체 보유 비중</caption>
              <thead>
                <tr>
                  <th scope="col">계좌</th>
                  <th scope="col">종목</th>
                  <th scope="col" className="num">비중</th>
                </tr>
              </thead>
              <tbody>
                {[...c.accounts, { id: '__overall', label: '전체(가중)', slices: overall.slices }].map((a) => (
                  <Fragment key={a.id}>
                    {a.slices.length === 0 ? (
                      <tr>
                        <th scope="row">{a.label}</th>
                        <td>보유 종목 없음</td>
                        <td className="num">-</td>
                      </tr>
                    ) : (
                      a.slices.map((s, i) => (
                        <tr key={s.label}>
                          {i === 0 && (
                            <th scope="row" rowSpan={a.slices.length}>
                              {a.label}
                            </th>
                          )}
                          <td>{s.label}</td>
                          <td className="num">{formatPct(s.share)}</td>
                        </tr>
                      ))
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}
