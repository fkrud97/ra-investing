import type { Warning } from '../../engine';

export interface WarningGroup { key: string; message: string; years: number[]; count: number }

/** 같은 코드·계좌의 반복 경고(연도별)를 한 줄로 묶는다. 순서는 첫 등장 순. */
export function groupWarnings(list: Warning[]): WarningGroup[] {
  const groups = new Map<string, WarningGroup>();
  const seen = new Set<string>();
  for (const w of list) {
    const exact = `${w.code}|${w.accountId ?? ''}|${w.year ?? ''}|${w.message}`;
    if (seen.has(exact)) continue;
    seen.add(exact);
    const key = w.year === undefined ? exact : `${w.code}|${w.accountId ?? ''}|byYear`;
    const g = groups.get(key);
    if (g) {
      g.count += 1;
      if (w.year !== undefined) g.years.push(w.year);
    } else {
      groups.set(key, { key, message: w.message, years: w.year === undefined ? [] : [w.year], count: 1 });
    }
  }
  return [...groups.values()];
}

function yearsText(years: number[]): string {
  const ys = [...years].sort((a, b) => a - b);
  if (ys.length <= 4) return ys.map((y) => `${y}년`).join(', ');
  return `${ys[0]}–${ys[ys.length - 1]}년 중 ${ys.length}개 연도`;
}

/** 경고 코드별 고치는 방법(화면 안내). 엔진 문구는 그대로 두고 덧붙인다. */
const FIX_HINTS: Record<string, string> = {
  FIN_INCOME_OVER_20M: '일반계좌의 분배형 ETF를 ISA·연금계좌로 옮기거나 분배가 적은 ETF로 바꾸면 줄어듭니다.',
  PENSION_LIMIT: '계좌·포트폴리오 탭에서 해당 계좌의 월 적립액을 연간 한도 안으로 낮추세요.',
  ISA_LIMIT: '계좌·포트폴리오 탭에서 ISA 월 적립액을 연간 한도 안으로 낮추세요.',
  UNKNOWN_REF: '계좌·포트폴리오 탭에서 ISA 만기 이전 대상 계좌를 지정하세요.',
  INVALID_ISA_TARGET: '계좌·포트폴리오 탭에서 ISA 만기 처리 방식과 이전 대상 계좌를 맞추세요.',
  UNKNOWN_ETF: '계좌·포트폴리오 탭에서 해당 비중을 목록에 있는 ETF로 바꾸세요.',
  UNCONFIRMED_REGULATION: '규제 시나리오 탭에서 확정된 규제(현행)로 바꿔 비교할 수 있습니다.',
};

export function fixHint(code: string): string | undefined {
  return FIX_HINTS[code];
}

/** 상태 아이콘: 글자색 토큰으로 그린다(색만으로 의미를 전달하지 않도록 항상 글자와 함께). */
export function StatusIcon({ tone }: { tone: 'warning' | 'critical' }) {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" className="mt-[0.1875rem] shrink-0">
      {tone === 'critical' ? (
        <>
          <circle cx="8" cy="8" r="6.75" fill="none" stroke="var(--critical-text)" strokeWidth="1.5" />
          <path d="M8 4.6v4.2" stroke="var(--critical-text)" strokeWidth="1.6" strokeLinecap="round" />
          <circle cx="8" cy="11.2" r="0.95" fill="var(--critical-text)" />
        </>
      ) : (
        <>
          <path d="M8 1.9l6.4 11.4H1.6z" fill="none" stroke="var(--warning-text)" strokeWidth="1.5" strokeLinejoin="round" />
          <path d="M8 6.2v3.3" stroke="var(--warning-text)" strokeWidth="1.6" strokeLinecap="round" />
          <circle cx="8" cy="11.4" r="0.9" fill="var(--warning-text)" />
        </>
      )}
    </svg>
  );
}

/** 입력 오류: 눈에 띄게(role=alert). */
export function ErrorList({ errors }: { errors: Warning[] }) {
  if (errors.length === 0) return null;
  return (
    <div role="alert" className="flex gap-2.5 rounded-lg bg-[var(--critical-wash)] px-4 py-3 text-[0.875rem]">
      <StatusIcon tone="critical" />
      <div className="flex min-w-0 flex-col gap-1">
        <p className="font-semibold text-[var(--critical-text)]">입력 오류: 결과를 계산할 수 없습니다</p>
        <ul className="flex list-disc flex-col gap-0.5 pl-4">
          {errors.map((e, i) => (
            <li key={`${e.code}-${i}`}>{e.message}</li>
          ))}
        </ul>
        <p className="text-[0.8125rem] text-[var(--text-secondary)]">위 입력값을 고치면 결과와 차트가 다시 계산됩니다.</p>
      </div>
    </div>
  );
}

/** 경고 한 줄: 아이콘 + 숨은 “경고” 라벨 + 문구 + 고치는 방법. */
export function WarningRow({ message, detail, hint }: { message: string; detail?: string; hint?: string }) {
  return (
    <li className="flex gap-2.5 rounded-md bg-[var(--warning-wash)] px-3 py-2.5 text-[0.875rem]">
      <StatusIcon tone="warning" />
      <span className="min-w-0">
        <span className="sr-only">경고: </span>
        {message}
        {detail && <span className="text-[var(--text-secondary)]"> ({detail})</span>}
        {hint && <span className="mt-0.5 block text-[0.8125rem] text-[var(--warning-text)]">{hint}</span>}
      </span>
    </li>
  );
}

/** 경고 목록: 아이콘 + “경고” 라벨 + 문구(색만으로 의미를 전달하지 않음). */
export function WarningList({ warnings }: { warnings: Warning[] }) {
  const groups = groupWarnings(warnings);
  return (
    <section className="flex flex-col gap-3" aria-labelledby="warning-list-title">
      <h3 id="warning-list-title" className="text-[1.0625rem] font-semibold">
        경고 <span className="text-[0.875rem] font-normal text-[var(--text-secondary)]">{groups.length}건</span>
      </h3>
      {groups.length === 0 ? (
        <p className="text-[0.875rem] text-[var(--text-secondary)]">경고 없음</p>
      ) : (
        <ul className="flex flex-col gap-2">
          {groups.map((g) => (
            <WarningRow
              key={g.key}
              message={g.years.length > 1 ? g.message.replace(/^\d{4}년 /, '') : g.message}
              detail={g.years.length > 1 ? yearsText(g.years) : undefined}
              hint={fixHint(g.key.split('|')[0])}
            />
          ))}
        </ul>
      )}
    </section>
  );
}
