import { useId, useState } from 'react';
import { formatKrw } from '../../lib/format';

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
  /** 라벨을 화면에서 숨김(표 머리줄이 대신 보일 때). 접근성 이름은 유지. */
  hideLabel?: boolean;
}

/** 원 단위 입력의 읽기 쉬운 금액(예: 6,000만 원) */
export function amountHint(v: number): string {
  const s = formatKrw(v);
  return s.endsWith('원') ? s : `${s} 원`;
}

const toDisplay = (v: number, kind: Props['kind']) =>
  kind === 'percent' ? String(Math.round(v * 100 * 10_000) / 10_000) : String(v);

/** 숫자 입력. 입력 중 문자열은 로컬에 두고, 유효한 숫자일 때만 상위로 전달한다. */
export function NumberField({ label, value, onChange, kind = 'plain', suffix, step, min, max, hint, hideLabel }: Props) {
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null);
  // 외부에서 값이 바뀌어 입력 중 문자열과 어긋나면 외부 값을 보여준다(예: 대체안 적용).
  const parsed = draft === null || draft.trim() === '' ? null : Number(draft);
  const shown =
    draft !== null && (parsed === null || Math.abs((kind === 'percent' ? parsed / 100 : parsed) - value) < 1e-9)
      ? draft
      : toDisplay(value, kind);
  const unit = suffix ?? (kind === 'percent' ? '%' : undefined);
  const amount = unit === '원' && Number.isFinite(value) ? amountHint(value) : null;
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <label htmlFor={id} className={hideLabel ? 'sr-only' : 'field-label'}>
        {label}
      </label>
      <div className="relative flex items-center">
        <input
          id={id}
          type="number"
          inputMode="decimal"
          className={`field-input text-right ${unit ? (unit.length > 1 ? 'pr-11' : 'pr-7') : ''}`}
          value={shown}
          step={step ?? (kind === 'percent' ? 0.1 : 1)}
          min={min}
          max={max}
          aria-describedby={amount || hint ? `${id}-hint` : undefined}
          onChange={(e) => {
            const text = e.target.value;
            setDraft(text);
            const n = Number(text);
            if (text.trim() !== '' && Number.isFinite(n)) onChange(kind === 'percent' ? n / 100 : n);
          }}
          onBlur={() => setDraft(null)}
        />
        {unit && (
          <span
            aria-hidden="true"
            className="pointer-events-none absolute right-2.5 text-[0.8125rem] text-[var(--text-secondary)]"
          >
            {unit}
          </span>
        )}
      </div>
      {(amount || hint) && (
        <span id={`${id}-hint`} className="field-hint">
          {amount && hint ? `${amount}, ${hint}` : (amount ?? hint)}
        </span>
      )}
    </div>
  );
}
