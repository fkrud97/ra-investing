export interface LedgerItem {
  label: string;
  /** null이면 빈 자리표시(—) */
  value: string | null;
  /** 큰 숫자 뒤에 보통 크기로 붙는 말(예: “까지 유지”) */
  valueSuffix?: string;
  secondary?: string;
  hint?: string;
}

interface Props {
  label: string;
  items: LedgerItem[];
}

/**
 * 요약 원장: 결론 숫자를 한 줄로. 라벨(작게) → 숫자(크게) → 보조 줄.
 * 칸 사이는 얇은 세로선, 모바일은 2×2(3칸이면 1열씩 쌓지 않고 2+1).
 */
export function LedgerStrip({ label, items }: Props) {
  const n = items.length;
  const cols = n >= 4 ? 'lg:grid-cols-4' : n === 3 ? 'lg:grid-cols-3' : 'lg:grid-cols-2';
  return (
    <section aria-label={label} className="border-t-2 border-b border-t-[var(--text-primary)] border-b-[var(--border)]">
      <dl className={`grid grid-cols-2 ${cols}`}>
        {items.map((it, i) => (
          <div
            key={it.label}
            className={`flex min-w-0 flex-col gap-1 py-4 pr-4 sm:pr-5 ${i % 2 === 1 ? 'border-l border-[var(--border)] pl-4 sm:pl-5' : ''} ${
              i >= 2 ? 'border-t border-[var(--border)]' : ''
            } lg:border-t-0 ${i > 0 ? 'lg:border-l lg:border-[var(--border)] lg:pl-5' : 'lg:pl-0'}`}
          >
            <dt className="text-[0.8125rem] font-medium text-[var(--text-secondary)]">{it.label}</dt>
            <dd className="text-[1.75rem] font-[650] leading-[1.15] tracking-[-0.02em] text-[var(--text-primary)] sm:text-[2.25rem]">
              {it.value ?? '—'}
              {it.value !== null && it.valueSuffix && (
                <span className="ml-0.5 text-[0.9375rem] font-medium tracking-normal">{it.valueSuffix}</span>
              )}
            </dd>
            {it.value !== null && it.secondary && (
              <dd className="text-[0.8125rem] leading-snug text-[var(--text-secondary)]">{it.secondary}</dd>
            )}
            {it.hint && <dd className="text-[0.8125rem] leading-snug text-[var(--text-secondary)]">{it.hint}</dd>}
          </div>
        ))}
      </dl>
    </section>
  );
}
