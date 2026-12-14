import type { Account, Etf } from '../engine';
import { holdingLabel } from './holdingLabel';

/** 도넛 차트 구성(계좌별 보유 비중, 전체 가중 비중). 색은 dataviz 고정 슬롯을 첫 등장 순서로 배정한다. */

export const MAX_SLICES = 8;
export const OTHER_LABEL = '기타';
/** '기타'는 계열 색이 아니라 회색 */
export const OTHER_COLOR = 'var(--text-secondary)';

export interface Slice { label: string; value: number; share: number; color: string }
/** firstYear: 계좌별 (초기 잔액 + 월 적립액×12) — 잔액이 없는 새 계좌도 비중에 들어가도록 1년 후 기준으로 가중. */
export type OverallBasis = 'firstYear' | 'none';

export interface Composition {
  /** 첫 등장 순서의 라벨(비중 > 0) */
  order: string[];
  colorOf(label: string): string;
  accounts: { id: string; label: string; slices: Slice[] }[];
  overall: { basis: OverallBasis; slices: Slice[] };
}

function toSlices(values: Map<string, number>, order: string[], keep: Set<string>, colorOf: (l: string) => string): Slice[] {
  const total = [...values.values()].reduce((s, v) => s + v, 0);
  if (total <= 0) return [];
  const out: Slice[] = [];
  let other = 0;
  for (const label of order) {
    const v = values.get(label);
    if (!v) continue;
    if (keep.has(label)) out.push({ label, value: v, share: v / total, color: colorOf(label) });
    else other += v;
  }
  if (other > 0) out.push({ label: OTHER_LABEL, value: other, share: other / total, color: OTHER_COLOR });
  return out;
}

export function buildComposition(accounts: Account[], etfs: Map<string, Etf>): Composition {
  const perAccount = accounts.map((a) => {
    const m = new Map<string, number>();
    for (const h of a.holdings) {
      if (!(h.weight > 0)) continue;
      const label = holdingLabel(h.etfId, a.kind, etfs);
      m.set(label, (m.get(label) ?? 0) + h.weight);
    }
    return m;
  });
  const order: string[] = [];
  for (const m of perAccount) for (const l of m.keys()) if (!order.includes(l)) order.push(l);
  const keep = new Set(order.length > MAX_SLICES ? order.slice(0, MAX_SLICES - 1) : order);
  const colorOf = (l: string) => (keep.has(l) ? `var(--series-${order.indexOf(l) + 1})` : OTHER_COLOR);

  const amountOf = (a: Account) => Math.max(0, a.initialBalance) + 12 * Math.max(0, a.monthlyContribution);
  const basis: OverallBasis = accounts.some((a) => amountOf(a) > 0) ? 'firstYear' : 'none';
  const overallValues = new Map<string, number>();
  if (basis !== 'none') {
    accounts.forEach((a, i) => {
      const amount = amountOf(a);
      for (const [l, w] of perAccount[i]) overallValues.set(l, (overallValues.get(l) ?? 0) + amount * w);
    });
  }
  return {
    order,
    colorOf,
    accounts: accounts.map((a, i) => ({ id: a.id, label: a.label, slices: toSlices(perAccount[i], order, keep, colorOf) })),
    overall: { basis, slices: basis === 'none' ? [] : toSlices(overallValues, order, keep, colorOf) },
  };
}
