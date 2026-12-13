import { TAX } from '../config/taxRules';
import { allocateContribution, type MonthCtx } from './accumulate';
import { sell, type HoldingState } from './holding';
import { accountValue, type AccountState } from './state';
import { annualTaxCredit, isaEarlyTerminationTax, isaSettlementTax, usCapitalGainsTax } from './tax';
import type { Account, HoldingTarget, Warning } from './types';

const isPension = (s: AccountState): boolean => s.kind === 'pension_savings' || s.kind === 'dc_irp';

/** Increment the per-account annual personal contribution counter (pension and ISA limits). */
export function recordContribution(s: AccountState, amount: number): AccountState {
  return { ...s, personalContribThisYear: s.personalContribThisYear + amount };
}

/**
 * Year-end credit: refund from annualTaxCredit; the part of (personal contributions + ISA conversions)
 * not covered by creditBase is added to bucket1 of pension accounts, proportional to each account's
 * (personalContribThisYear + isaConversionThisYear). Resets both counters on ALL accounts.
 */
export function yearEndTaxCredit(
  states: AccountState[], accounts: Account[], annualSalary: number,
): { states: AccountState[]; refund: number; creditBase: number } {
  // Only accounts present in `accounts` contribute (unknown ids are ignored).
  const known = new Set(accounts.map((a) => a.id));
  const sum = (kind: AccountState['kind'], f: (s: AccountState) => number): number =>
    states.filter((s) => s.kind === kind && known.has(s.id)).reduce((t, s) => t + f(s), 0);
  const psP = sum('pension_savings', (s) => s.personalContribThisYear);
  const irpP = sum('dc_irp', (s) => s.personalContribThisYear);
  const conv = states.filter((s) => known.has(s.id)).reduce((t, s) => t + s.isaConversionThisYear, 0);
  const { creditBase, credit } = annualTaxCredit({
    pensionSavingsPersonal: psP, irpPersonal: irpP, isaConversion: conv, annualSalary,
  });
  const nonCredited = Math.max(0, psP + irpP + conv - creditBase);
  const weight = (s: AccountState): number => (isPension(s) && known.has(s.id) ? s.personalContribThisYear + s.isaConversionThisYear : 0);
  const totalW = states.reduce((t, s) => t + weight(s), 0);
  const out = states.map((s) => ({
    ...s,
    bucket1: s.bucket1 + (totalW > 0 ? (nonCredited * weight(s)) / totalW : 0),
    personalContribThisYear: 0,
    isaConversionThisYear: 0,
  }));
  return { states: out, refund: credit, creditBase };
}

/** Buy the refund into the target account using its configured holding targets. */
export function applyRefund(
  states: AccountState[], targetId: string | undefined, refund: number, ctx: MonthCtx, accounts: Account[],
): AccountState[] {
  if (!targetId) return states;
  const acct = accounts.find((a) => a.id === targetId);
  if (!acct || !states.some((s) => s.id === targetId)) return states;
  return states.map((s) => (s.id === targetId
    ? recordContribution(allocateContribution(s, acct.holdings, refund, ctx), refund)
    : s));
}

/**
 * ISA liquidation: tax on accumulated isaTaxableIncome only; account is emptied and a new cycle starts next month.
 * `early` (중도해지, < 3 years held): 15.4% on the whole positive income, no allowance and no 9.9% rate (R13).
 */
export function settleIsa(
  s: AccountState, account: Account, ctx: MonthCtx, opts: { early?: boolean } = {},
): { s: AccountState; tax: number; proceeds: number } {
  const value = accountValue(s);
  const tax = opts.early
    ? isaEarlyTerminationTax(s.isaTaxableIncome)
    : isaSettlementTax(Math.max(0, s.isaTaxableIncome), account.isaType ?? 'general');
  const holdings = s.holdings.map((h) => ({ ...h, value: 0, costBasis: 0, deferredTaxable: 0 }));
  return {
    s: { ...s, cash: 0, holdings, isaTaxableIncome: 0, isaStartMonth: ctx.monthIndex + 1 },
    tax, proceeds: value - tax,
  };
}

/**
 * Receive money (e.g. ISA proceeds). Counts toward ISA conversion credit, toward personal contributions, or —
 * with `uncredited` — goes straight to bucket1 (tax-free principal that never earns a credit).
 */
export function transferIn(
  s: AccountState, targets: HoldingTarget[], amount: number, ctx: MonthCtx,
  opts: { countsAsIsaConversion: boolean; uncredited?: boolean },
): AccountState {
  const bought = allocateContribution(s, targets, amount, ctx);
  if (opts.uncredited) return { ...bought, bucket1: bought.bucket1 + amount };
  return opts.countsAsIsaConversion
    ? { ...bought, isaConversionThisYear: bought.isaConversionThisYear + amount }
    : recordContribution(bought, amount);
}

/** taxable_us only: realize unrealized gain up to the remaining 2.5M deduction by raising cost basis. */
export function harvestUsGains(s: AccountState): AccountState {
  if (s.kind !== 'taxable_us') return s;
  const gains = s.holdings.map((h) => Math.max(0, h.value - h.costBasis));
  const total = gains.reduce((t, g) => t + g, 0);
  const room = Math.max(0, TAX.usCapGainsDeduction.value - s.realizedUsGainThisYear);
  const realize = Math.min(total, room);
  if (realize <= 0 || total <= 0) return s;
  return {
    ...s,
    holdings: s.holdings.map((h, i) => ({ ...h, costBasis: h.costBasis + (gains[i] * realize) / total })),
    realizedUsGainThisYear: s.realizedUsGainThisYear + realize,
  };
}

/**
 * Year-end US capital gains tax on the year's realized gain, less what withdrawals already prepaid.
 * Paid from cash first, then by selling holdings proportionally. Resets both counters.
 * Simplification: these sales do not realize further gain (not added to the counter, no extra tax).
 */
export function usYearEndTax(s: AccountState): { s: AccountState; tax: number } {
  const tax = Math.max(0, usCapitalGainsTax(s.realizedUsGainThisYear) - s.usTaxPrepaidThisYear);
  const fromCash = Math.min(s.cash, tax);
  let remaining = tax - fromCash;
  const totalValue = s.holdings.reduce((t, h) => t + h.value, 0);
  let holdings: HoldingState[] = s.holdings;
  if (remaining > 0 && totalValue > 0) {
    const need = Math.min(remaining, totalValue);
    holdings = s.holdings.map((h) => sell(h, (need * h.value) / totalValue).h);
    remaining -= need;
  }
  return { s: { ...s, cash: s.cash - fromCash, holdings, realizedUsGainThisYear: 0, usTaxPrepaidThisYear: 0 }, tax };
}

/**
 * Clamp this month's requested personal contributions to annual limits. Pension (pension_savings + dc_irp)
 * is combined across accounts in input order; ISA likewise. Emits one warning per clamped account.
 */
export function contributionLimits(
  states: AccountState[], accounts: Account[], amountByAccount: Record<string, number>, year: number,
): { allowed: Record<string, number>; warnings: Warning[] } {
  const allowed: Record<string, number> = {};
  const warnings: Warning[] = [];
  const stateOf = new Map(states.map((s) => [s.id, s]));
  const pools = [
    { code: 'PENSION_LIMIT', limit: TAX.pensionAnnualContributionLimit.value, kinds: ['pension_savings', 'dc_irp'], name: '연금계좌 납입한도' },
    { code: 'ISA_LIMIT', limit: TAX.isaAnnualLimit.value, kinds: ['isa'], name: 'ISA 연 납입한도' },
  ];
  const remaining = pools.map((p) =>
    p.limit - states.filter((s) => p.kinds.includes(s.kind)).reduce((t, s) => t + s.personalContribThisYear, 0));
  for (const a of accounts) {
    const req = Math.max(0, amountByAccount[a.id] ?? 0);
    const pi = pools.findIndex((p) => p.kinds.includes(a.kind));
    if (pi < 0 || !stateOf.has(a.id)) { allowed[a.id] = req; continue; }
    const ok = Math.min(req, Math.max(0, remaining[pi]));
    remaining[pi] -= ok;
    allowed[a.id] = ok;
    if (ok < req) {
      warnings.push({
        code: pools[pi].code, accountId: a.id, year,
        message: `${a.label}: ${pools[pi].name}(${pools[pi].limit.toLocaleString('ko-KR')}원) 초과분 납입 제외`,
      });
    }
  }
  return { allowed, warnings };
}
