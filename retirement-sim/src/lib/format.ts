function groupThousands(intStr: string): string {
  return intStr.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

/** 금액(원) → '12.3억' / '1,234만' / '9,999원'. 음수는 앞에 '-'. */
export function formatKrw(n: number): string {
  if (!Number.isFinite(n)) return '-';
  const sign = n < 0 ? '-' : '';
  const a = Math.abs(n);
  if (a >= 100_000_000) {
    const [i, f] = (a / 100_000_000).toFixed(1).split('.');
    return `${sign}${groupThousands(i)}.${f}억`;
  }
  if (a >= 10_000) return `${sign}${groupThousands(String(Math.round(a / 10_000)))}만`;
  return `${sign}${groupThousands(String(Math.round(a)))}원`;
}

/** 0.0525 → '5.3%' */
export function formatPct(n: number, digits = 1): string {
  return `${(n * 100).toFixed(digits)}%`;
}
