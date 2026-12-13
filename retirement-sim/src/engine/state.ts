import { splitByWeights, type HoldingState } from './holding';
import type { Account, AccountKind, Etf } from './types';

export interface AccountState {
  id: string; kind: AccountKind; cash: number; holdings: HoldingState[];
  bucket1: number; bucket2: number; isaStartMonth: number; isaTaxableIncome: number; pensionYearOffset: number;
  realizedUsGainThisYear: number; personalContribThisYear: number; isaConversionThisYear: number;
  /** US capital gains tax already charged on withdrawal sales this year (credited at year end). */
  usTaxPrepaidThisYear: number;
}

/** Holdings whose ETF is unknown in `etfs` (and any unallocated weight) stay in cash. */
export function initAccountState(a: Account, etfs: Map<string, Etf>): AccountState {
  const known = a.holdings.filter((t) => etfs.has(t.etfId));
  const basisTotal = a.initialCostBasis ?? a.initialBalance;
  const { parts } = splitByWeights(known, 1);
  const holdings: HoldingState[] = parts.map((p) => ({
    etfId: p.etfId, value: a.initialBalance * p.amount, costBasis: basisTotal * p.amount, deferredTaxable: 0,
  }));
  const invested = holdings.reduce((s, h) => s + h.value, 0);
  const isPension = a.kind === 'pension_savings' || a.kind === 'dc_irp';
  const isDC = a.kind === 'dc_irp' && a.subtype === 'DC';
  return {
    id: a.id, kind: a.kind, cash: a.initialBalance - invested, holdings,
    bucket1: isPension && !isDC ? a.initialBucket1 ?? 0 : 0,
    bucket2: isDC ? a.initialBalance : isPension ? a.initialBucket2 ?? 0 : 0,
    isaStartMonth: a.isaElapsedMonths ? -a.isaElapsedMonths : 0,
    isaTaxableIncome: a.initialIsaTaxableIncome ?? 0,
    pensionYearOffset: a.pensionYearOffset ?? 0,
    realizedUsGainThisYear: 0, personalContribThisYear: 0, isaConversionThisYear: 0, usTaxPrepaidThisYear: 0,
  };
}

export function accountValue(s: AccountState): number {
  return s.cash + s.holdings.reduce((t, h) => t + h.value, 0);
}
