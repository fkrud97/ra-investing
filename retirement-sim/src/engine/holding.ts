import type { DistributionFreq, Etf } from './types';

export interface HoldingState { etfId: string; value: number; costBasis: number; deferredTaxable: number }

const monthly = (annual: number): number => (1 + annual) ** (1 / 12) - 1;

export function monthlyPriceGrowth(etf: Etf): number {
  const annual = etf.isTR
    ? etf.expectedReturn - etf.totalFee
    : etf.expectedReturn - etf.totalFee - etf.expectedYield;
  return monthly(annual);
}

export function growHolding(h: HoldingState, etf: Etf): HoldingState {
  const gain = h.value * monthlyPriceGrowth(etf);
  let deferred = h.deferredTaxable;
  if (etf.isTR) {
    const yieldPart = h.value * monthly(etf.expectedYield);
    deferred += (gain - yieldPart) * etf.taxableGainRatio + yieldPart * (1 - etf.taxFreeRatio);
  } else {
    deferred += gain * etf.taxableGainRatio;
  }
  return { ...h, value: h.value + gain, deferredTaxable: deferred };
}

const DEFAULT_MONTHS: Record<Exclude<DistributionFreq, 'none' | 'monthly'>, number[]> = {
  quarterly: [3, 6, 9, 12],
  semiannual: [6, 12],
  annual: [12],
};

export function isDistributionMonth(freq: DistributionFreq, calendarMonth: number, months?: number[]): boolean {
  if (months) return months.includes(calendarMonth);
  if (freq === 'none') return false;
  if (freq === 'monthly') return true;
  return DEFAULT_MONTHS[freq].includes(calendarMonth);
}

export function distributionGross(h: HoldingState, etf: Etf, calendarMonth: number): number {
  if (etf.isTR || etf.distributionFreq === 'none') return 0;
  const months = etf.distributionMonths;
  if (!isDistributionMonth(etf.distributionFreq, calendarMonth, months)) return 0;
  const count = months ? months.length : etf.distributionFreq === 'monthly' ? 12 : DEFAULT_MONTHS[etf.distributionFreq].length;
  return (h.value * etf.expectedYield) / count;
}

export function buy(h: HoldingState, amount: number): HoldingState {
  return { ...h, value: h.value + amount, costBasis: h.costBasis + amount };
}

export function sell(h: HoldingState, amount: number): { h: HoldingState; basisSold: number; deferredSold: number } {
  const sold = Math.min(Math.max(amount, 0), h.value);
  const f = h.value > 0 ? sold / h.value : 0;
  const basisSold = h.costBasis * f;
  const deferredSold = h.deferredTaxable * f;
  return {
    h: { ...h, value: h.value - sold, costBasis: h.costBasis - basisSold, deferredTaxable: h.deferredTaxable - deferredSold },
    basisSold,
    deferredSold,
  };
}

/** Split `amount` by target weights over the targets passed in `known`. Weights summing >1 are normalised;
 *  any shortfall (weights <1) is returned as `rest`. */
export function splitByWeights(
  targets: { etfId: string; weight: number }[], amount: number,
): { parts: { etfId: string; amount: number }[]; rest: number } {
  const sum = targets.reduce((s, t) => s + Math.max(t.weight, 0), 0);
  const scale = sum > 1 ? 1 / sum : 1;
  const parts = targets.filter((t) => t.weight > 0).map((t) => ({ etfId: t.etfId, amount: amount * t.weight * scale }));
  const used = parts.reduce((s, p) => s + p.amount, 0);
  return { parts, rest: amount - used };
}
