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

function StatusIcon({ critical }: { critical: boolean }) {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" className="mt-0.5 shrink-0">
      {critical ? (
        <>
          <circle cx="8" cy="8" r="7" fill="var(--status-critical)" />
          <path d="M5.5 5.5l5 5M10.5 5.5l-5 5" stroke="#fff" strokeWidth="1.6" strokeLinecap="round" />
        </>
      ) : (
        <>
          <path d="M8 1.5l7 12.5H1z" fill="var(--status-warning)" />
          <path d="M8 6v3.6" stroke="#0b0b0b" strokeWidth="1.6" strokeLinecap="round" />
          <circle cx="8" cy="11.6" r="0.9" fill="#0b0b0b" />
        </>
      )}
    </svg>
  );
}

/** 입력 오류: 눈에 띄게(role=alert). */
export function ErrorList({ errors }: { errors: Warning[] }) {
  if (errors.length === 0) return null;
  return (
    <div role="alert" className="rounded-lg border border-[var(--status-critical)] bg-[var(--critical-wash)] p-4">
      <p className="mb-2 flex items-center gap-2 font-semibold text-[var(--critical-text)]">
        <StatusIcon critical /> 입력 오류 — 결과를 계산할 수 없습니다
      </p>
      <ul className="flex list-disc flex-col gap-1 pl-8 text-sm">
        {errors.map((e, i) => (
          <li key={`${e.code}-${i}`}>{e.message}</li>
        ))}
      </ul>
    </div>
  );
}

/** 경고 목록: 아이콘 + “경고” 라벨 + 문구(색만으로 의미를 전달하지 않음). */
export function WarningList({ warnings }: { warnings: Warning[] }) {
  const groups = groupWarnings(warnings);
  return (
    <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4" aria-labelledby="warning-list-title">
      <h3 id="warning-list-title" className="mb-2 text-base font-semibold">
        경고 <span className="text-sm font-normal text-[var(--text-secondary)]">{groups.length}건</span>
      </h3>
      {groups.length === 0 ? (
        <p className="text-sm text-[var(--text-secondary)]">경고 없음</p>
      ) : (
        <ul className="flex flex-col gap-2">
          {groups.map((g) => (
            <li key={g.key} className="flex gap-2 rounded-md bg-[var(--warning-wash)] px-3 py-2 text-sm">
              <StatusIcon critical={false} />
              <span>
                <span className="sr-only">경고: </span>
                {g.years.length > 1 ? g.message.replace(/^\d{4}년 /, '') : g.message}
                {g.years.length > 1 && (
                  <span className="text-[var(--text-secondary)]"> ({yearsText(g.years)})</span>
                )}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
