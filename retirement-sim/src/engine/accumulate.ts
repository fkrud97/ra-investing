import { DEFAULT_SAFE_ETF_ID, effectiveClass } from './accountRules';
import { buy, distributionGross, growHolding, sell, splitByWeights, type HoldingState } from './holding';
import type { AccountState } from './state';
import { distributionTax } from './tax';
import type { Etf, HoldingTarget, Options, RegulationConfig } from './types';

export interface MonthCtx {
  monthIndex: number; calendarYear: number; calendarMonth: number; age: number;
  etfs: Map<string, Etf>; reg: RegulationConfig; options: Options;
}

const EPS = 1e-9;

function upsertBuy(holdings: HoldingState[], etfId: string, amount: number): HoldingState[] {
  const i = holdings.findIndex((h) => h.etfId === etfId);
  if (i < 0) return [...holdings, buy({ etfId, value: 0, costBasis: 0, deferredTaxable: 0 }, amount)];
  return holdings.map((h, j) => (j === i ? buy(h, amount) : h));
}

function isRisky(etfId: string, ctx: MonthCtx): boolean {
  const etf = ctx.etfs.get(etfId);
  return !etf || effectiveClass(etf, ctx.reg) !== 'safe';
}

/** Risky share of total account value (holdings + cash). Cash counts as non-risky; 'excluded' and unknown ETFs count as risky. */
function riskyShare(s: AccountState, ctx: MonthCtx): { share: number; riskyValue: number; total: number } {
  const total = s.cash + s.holdings.reduce((t, h) => t + h.value, 0);
  const riskyValue = s.holdings.filter((h) => isRisky(h.etfId, ctx)).reduce((t, h) => t + h.value, 0);
  return { share: total > 0 ? riskyValue / total : 0, riskyValue, total };
}

function safeTargets(targets: HoldingTarget[], ctx: MonthCtx): HoldingTarget[] {
  const safe = targets.filter((t) => t.weight > 0 && ctx.etfs.has(t.etfId) && !isRisky(t.etfId, ctx));
  if (safe.length > 0) return safe;
  return ctx.etfs.has(DEFAULT_SAFE_ETF_ID) ? [{ etfId: DEFAULT_SAFE_ETF_ID, weight: 1 }] : [];
}

function distribute(s: AccountState, targets: HoldingTarget[], amount: number, ctx: MonthCtx, normalise: boolean): AccountState {
  const usable = targets.filter((t) => ctx.etfs.has(t.etfId));
  let parts: { etfId: string; amount: number }[];
  let rest: number;
  if (normalise) {
    const sum = usable.reduce((t, x) => t + Math.max(x.weight, 0), 0);
    if (sum <= 0) { parts = []; rest = amount; } else {
      parts = usable.filter((t) => t.weight > 0).map((t) => ({ etfId: t.etfId, amount: (amount * t.weight) / sum }));
      rest = 0;
    }
  } else ({ parts, rest } = splitByWeights(usable, amount));
  let holdings = s.holdings;
  for (const p of parts) holdings = upsertBuy(holdings, p.etfId, p.amount);
  return { ...s, holdings, cash: s.cash + rest };
}

export function allocateContribution(s: AccountState, targets: HoldingTarget[], amount: number, ctx: MonthCtx): AccountState {
  if (amount <= 0) return s;
  if (s.kind === 'dc_irp' && ctx.reg.overLimitPolicy === 'blockNewBuys' && riskyShare(s, ctx).share > ctx.reg.riskCap + EPS) {
    return distribute(s, safeTargets(targets, ctx), amount, ctx, true);
  }
  return distribute(s, targets, amount, ctx, false);
}

export function growAndDistribute(
  s: AccountState, ctx: MonthCtx,
): { s: AccountState; distributionsGross: number; tax: number; taxableKrDistribution: number } {
  let cash = s.cash;
  let isaIncome = s.isaTaxableIncome;
  let gross = 0, tax = 0, krTaxable = 0;
  const holdings = s.holdings.map((h0) => {
    const etf = ctx.etfs.get(h0.etfId);
    if (!etf) return h0;
    let h = growHolding(h0, etf);
    if (s.kind === 'isa') {
      isaIncome += h.deferredTaxable - h0.deferredTaxable;
    }
    if (s.kind !== 'taxable_kr') h = { ...h, deferredTaxable: h0.deferredTaxable };
    const g = distributionGross(h, etf, ctx.calendarMonth);
    if (g > 0) {
      const t = distributionTax(g, etf, s.kind);
      gross += g; tax += t;
      if (s.kind === 'taxable_kr') krTaxable += g * (1 - etf.taxFreeRatio);
      if (s.kind === 'isa') isaIncome += g * (1 - etf.taxFreeRatio);
      if (ctx.options.reinvestDistributions) h = buy(h, g - t); else cash += g - t;
    }
    return h;
  });
  return {
    s: { ...s, holdings, cash, isaTaxableIncome: isaIncome },
    distributionsGross: gross, tax, taxableKrDistribution: krTaxable,
  };
}

/** Pure rebalance step. The caller is responsible for checking overLimitPolicy and account kind (dc_irp). */
export function forceRebalance(s: AccountState, targets: HoldingTarget[], ctx: MonthCtx): AccountState {
  const { riskyValue, total } = riskyShare(s, ctx);
  const excess = riskyValue - ctx.reg.riskCap * total;
  if (total <= 0 || excess <= EPS) return s;
  const holdings = s.holdings.map((h) => (isRisky(h.etfId, ctx) ? sell(h, (h.value * excess) / riskyValue).h : h));
  return distribute({ ...s, holdings }, safeTargets(targets, ctx), excess, ctx, true);
}
