import { useId, useState } from 'react';

interface Props {
  label: string;
  value: number;
  onChange(v: number): void;
  /** 'percent': 0~1 값을 %로 입력받는다. */
  kind?: 'plain' | 'percent';
  suffix?: string;
  step?: number;
  min?: number;
  max?: number;
  hint?: string;
}

const toDisplay = (v: number, kind: Props['kind']) =>
  kind === 'percent' ? String(Math.round(v * 100 * 10_000) / 10_000) : String(v);

/** 숫자 입력. 입력 중 문자열은 로컬에 두고, 유효한 숫자일 때만 상위로 전달한다. */
export function NumberField({ label, value, onChange, kind = 'plain', suffix, step, min, max, hint }: Props) {
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null);
  // 외부에서 값이 바뀌어 입력 중 문자열과 어긋나면 외부 값을 보여준다(예: 대체안 적용).
  const parsed = draft === null || draft.trim() === '' ? null : Number(draft);
  const shown =
    draft !== null && (parsed === null || Math.abs((kind === 'percent' ? parsed / 100 : parsed) - value) < 1e-9)
      ? draft
      : toDisplay(value, kind);
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-xs text-[var(--text-secondary)]">
        {label}
      </label>
      <div className="flex items-center gap-1">
        <input
          id={id}
          type="number"
          inputMode="decimal"
          className="w-full min-w-0 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm tabular-nums focus:outline-2 focus:outline-[var(--accent)]"
          value={shown}
          step={step ?? (kind === 'percent' ? 0.1 : 1)}
          min={min}
          max={max}
          onChange={(e) => {
            const text = e.target.value;
            setDraft(text);
            const n = Number(text);
            if (text.trim() !== '' && Number.isFinite(n)) onChange(kind === 'percent' ? n / 100 : n);
          }}
          onBlur={() => setDraft(null)}
        />
        {(suffix ?? (kind === 'percent' ? '%' : undefined)) && (
          <span className="shrink-0 text-xs text-[var(--text-secondary)]">
            {suffix ?? '%'}
          </span>
        )}
      </div>
      {hint && <span className="text-xs text-[var(--text-secondary)]">{hint}</span>}
    </div>
  );
}
