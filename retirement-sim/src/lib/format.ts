function groupThousands(intStr: string): string {
  return intStr.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

/**
 * 금액(원) → '12.3억' / '1,234만' / '9,999원'.
 * 단위는 반올림 후에 정한다(99,999,999 → '1.0억', 9,999.6 → '1만').
 * 부호도 반올림 후 값 기준이라 '-0원'은 나오지 않는다.
 */
export function formatKrw(n: number): string {
  if (!Number.isFinite(n)) return '-';
  const a = Math.abs(n);
  const won = Math.round(a);
  const sign = n < 0 && won !== 0 ? '-' : '';
  if (won < 10_000) return `${sign}${groupThousands(String(won))}원`;
  const man = Math.round(a / 10_000);
  if (man < 10_000) return `${sign}${groupThousands(String(man))}만`;
  const tenths = Math.round(a / 10_000_000);
  const i = Math.floor(tenths / 10);
  const f = tenths % 10;
  return `${sign}${groupThousands(String(i))}.${f}억`;
}

/** 0.0525 → '5.3%'. 반올림 결과가 0이면 부호를 붙이지 않는다('-0.0%' 없음). */
export function formatPct(n: number, digits = 1): string {
  if (!Number.isFinite(n)) return '-';
  const s = (n * 100).toFixed(digits);
  return `${Number(s) === 0 ? s.replace('-', '') : s}%`;
}

/** 금액(원) → '1,234,567원' (툴팁·표용 원 단위 전체 표기). */
export function formatWon(n: number): string {
  if (!Number.isFinite(n)) return '-';
  const won = Math.round(Math.abs(n));
  return `${n < 0 && won !== 0 ? '-' : ''}${groupThousands(String(won))}원`;
}
