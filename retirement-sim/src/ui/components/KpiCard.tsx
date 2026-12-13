interface Props {
  label: string;
  /** null이면 빈 자리표시(—) */
  value: string | null;
  secondary?: string;
  hint?: string;
}

/** 스탯 타일: 라벨 · 값 · 보조 줄. 텍스트는 텍스트 토큰만 사용. */
export function KpiCard({ label, value, secondary, hint }: Props) {
  return (
    <section
      className="flex flex-col gap-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4"
      aria-label={label}
    >
      <h3 className="text-sm text-[var(--text-secondary)]">{label}</h3>
      <p className="text-2xl font-semibold text-[var(--text-primary)]">{value ?? '—'}</p>
      {value !== null && secondary && <p className="text-sm text-[var(--text-secondary)]">{secondary}</p>}
      {hint && <p className="text-xs text-[var(--text-secondary)]">{hint}</p>}
    </section>
  );
}
