import { useId, useState, type ReactNode } from 'react';
import type { Recommendation } from '../../data/recommendations';

export interface RecOption {
  /** 화면 문구: '추천 60세', '보수적 95세', '추천값 2%' */
  text: string;
  value: number;
  /** 적용 버튼 접근성 이름 */
  applyLabel: string;
}

interface Props {
  /** 입력 이름(그룹 이름은 `${label} 추천`) */
  label: string;
  value: number;
  rec: Recommendation;
  /** 첫 항목이 주 추천값 */
  options: RecOption[];
  /** 주 추천값과 같을 때/다를 때 배지를 보여 줄지(비율 입력) */
  badge?: boolean;
  /** 적용 버튼 글자 */
  applyText: string;
  onApply(v: number): void;
  /** 근거 펼침에 덧붙일 내용 */
  extra?: ReactNode;
}

const host = (url: string) => {
  try {
    return new URL(url).hostname.replace(/^www\./, '');
  } catch {
    return url;
  }
};

const same = (a: number, b: number) => Math.abs(a - b) < 1e-9;

/** 추천값 한 줄 + [적용] + 근거 펼치기. 사용자 값을 자동으로 덮어쓰지 않는다. */
export function RecommendationNote({ label, value, rec, options, badge, applyText, onApply, extra }: Props) {
  const [open, setOpen] = useState(false);
  const detailId = useId();
  const primary = options[0];
  const isRec = same(value, primary.value);
  return (
    <div role="group" aria-label={`${label} 추천`} className="flex min-w-0 flex-col gap-1 text-[0.8125rem] leading-snug">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        {badge && (
          <span className={isRec ? 'badge badge-accent' : 'badge'}>{isRec ? '추천값' : '직접 입력'}</span>
        )}
        {rec.isAssumption && <span className="badge">가정</span>}
        {options.map((o, i) => (
          <span key={o.text} className="inline-flex items-center gap-1.5">
            <span className={i === 0 ? 'font-medium' : 'text-[var(--text-secondary)]'}>{o.text}</span>
            {!same(value, o.value) && (
              <button type="button" className="btn-text text-[0.8125rem] max-sm:!items-center" aria-label={o.applyLabel} onClick={() => onApply(o.value)}>
                {i === 0 ? applyText : '적용'}
              </button>
            )}
          </span>
        ))}
      </div>
      <p className="text-[var(--text-secondary)]">
        {rec.basis}{' '}
        <button
          type="button"
          className="btn-text text-[0.8125rem]"
          aria-expanded={open}
          aria-controls={detailId}
          aria-label={`${label} 근거`}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? '근거 접기' : '근거'}
        </button>
      </p>
      <div id={detailId} hidden={!open} className="flex flex-col gap-1 border-l-2 border-[var(--border)] pl-2.5 text-[var(--text-secondary)]">
        {open && (
          <>
            <p>{rec.detail}</p>
            {extra}
            <p>
              기준일 {rec.asOf} · {rec.verified ? '출처 확인' : '미확인'}
              {rec.isAssumption ? ' · 가정' : ''}
            </p>
            {rec.sources.length > 0 ? (
              <p className="flex flex-wrap gap-x-2">
                출처:
                {rec.sources.map((s) => (
                  <a key={s} href={s} target="_blank" rel="noreferrer" className="break-all">
                    {host(s)}
                  </a>
                ))}
              </p>
            ) : (
              <p>출처: 공식 근거 없음</p>
            )}
          </>
        )}
      </div>
    </div>
  );
}
