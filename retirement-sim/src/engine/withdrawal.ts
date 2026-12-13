import { TAX } from '../config/taxRules';
import { sell } from './holding';
import { accountValue, type AccountState } from './state';
import {
  bucket3Tax, pensionAgeRate, pensionPayoutLimit, retirementIncomeReduction, usCapitalGainsTax,
} from './tax';
import { isPensionKind, pensionBuckets } from './valuation';
import type { Account, Etf, Options, WithdrawalRow, WithdrawalSource, WithdrawalTier } from './types';

export interface WithdrawalYear {
  year: number; age: number; pensionStartAge: number; calendarYear: number;
  /** Calendar year in which pensionStartAge is reached (수령연차 1년차). */
  pensionStartCalendarYear: number;
  options: Options;
  /** Unused; reserved for future per-ETF withdrawal rules. */
  etfs: Map<string, Etf>;
}

const EPS = 1e-6;
const MAX_ITER = 60;

/**
 * Smallest gross in [0, avail] whose net reaches `need` (bisection, ≤60 iterations, sub-won precision).
 * If even `avail` does not reach `need`, returns `avail` (or 0 when its net is not positive).
 */
function solveGross(avail: number, net: (g: number) => number, need: number): number {
  if (avail <= EPS || need <= EPS) return 0;
  const full = net(avail);
  if (full <= 0) return 0;
  if (full <= need) return avail;
  let lo = 0;
  let hi = avail;
  for (let k = 0; k < MAX_ITER && hi - lo > 1e-4; k++) {
    const mid = (lo + hi) / 2;
    if (net(mid) >= need) hi = mid; else lo = mid;
  }
  return hi;
}

/** Take `amount` from the account: cash first, then holdings proportionally. Pure. */
function takeFrom(s: AccountState, amount: number): { s: AccountState; gain: number; deferred: number } {
  const fromCash = Math.min(Math.max(s.cash, 0), amount);
  const rest = amount - fromCash;
  const hv = s.holdings.reduce((t, h) => t + h.value, 0);
  let gain = 0;
  let deferred = 0;
  let holdings = s.holdings;
  if (rest > 0 && hv > 0) {
    const sold = Math.min(rest, hv);
    holdings = s.holdings.map((h) => {
      const amt = (sold * h.value) / hv;
      const r = sell(h, amt);
      gain += amt - r.basisSold;
      deferred += Math.max(0, r.deferredSold);
      return r.h;
    });
  }
  return { s: { ...s, cash: s.cash - fromCash, holdings }, gain, deferred };
}

/** b1/b2 are the scaled (pensionBuckets) view; `scale` = scaled/raw (<1 only after losses), constant within the year. */
interface PensionWork { b1: number; b2: number; scale: number; limit: number; used: number; yearIndex: number }

/**
 * Plan one year's withdrawal (start of year) to deliver `needNet` after tax.
 * Tier order (spec §5.4, §7-1 2·5); within a tier, accounts in input order. ISA accounts are skipped.
 */
export function planYearWithdrawal(
  states: AccountState[], accounts: Account[], needNet: number, y: WithdrawalYear,
): { states: AccountState[]; row: WithdrawalRow; tax: number } {
  const cur = states.slice();
  const idx = new Map(states.map((s, i) => [s.id, i]));
  const order = accounts.map((a) => idx.get(a.id)).filter((i): i is number => i !== undefined);
  const sources: WithdrawalSource[] = [];
  let remaining = Math.max(0, needNet);
  let totalTax = 0;
  let totalB3 = 0; // in-limit bucket3 withdrawals this year, all pension accounts
  const started = y.age >= y.pensionStartAge;
  const ageRate = pensionAgeRate(y.age, y.options.lifeAnnuity);

  const pw = new Map<number, PensionWork>();
  for (const i of order) {
    const s = cur[i];
    if (!isPensionKind(s.kind)) continue;
    const { b1, b2 } = pensionBuckets(s);
    const raw = Math.max(0, s.bucket1) + Math.max(0, s.bucket2);
    const scale = raw > 0 && b1 + b2 < raw ? (b1 + b2) / raw : 1;
    const yearIndex = y.calendarYear - y.pensionStartCalendarYear + 1 + s.pensionYearOffset;
    pw.set(i, { b1, b2, scale, limit: pensionPayoutLimit(accountValue(s), yearIndex), used: 0, yearIndex });
  }
  const b3Of = (i: number): number => {
    const w = pw.get(i)!;
    return Math.max(0, accountValue(cur[i]) - w.b1 - w.b2);
  };
  const room = (i: number): number => {
    const w = pw.get(i)!;
    return Math.max(0, w.limit - w.used);
  };
  const done = (): boolean => remaining <= EPS;
  const record = (i: number, tier: WithdrawalTier, gross: number, tax: number): void => {
    if (gross <= EPS) return;
    const last = sources[sources.length - 1];
    if (last && last.accountId === cur[i].id && last.tier === tier && tier === 'overLimit') {
      last.gross += gross;
      last.tax += tax;
    } else {
      sources.push({ accountId: cur[i].id, tier, gross, tax });
    }
    totalTax += tax;
    remaining = Math.max(0, remaining - (gross - tax));
  };

  /** Pension withdrawal of `g` from bucket k (cash first, then holdings; no sale tax). */
  const pensionTake = (i: number, g: number, k: 1 | 2 | 3, inLimit: boolean): void => {
    const w = pw.get(i)!;
    if (k === 1) w.b1 = Math.max(0, w.b1 - g);
    if (k === 2) w.b2 = Math.max(0, w.b2 - g);
    if (inLimit) w.used += g;
    // Persist raw buckets (scaling is never stored): raw shrinks by g/scale, so pensionBuckets keeps
    // reporting the same scaled view minus g. Untouched buckets keep their raw value.
    const next = takeFrom(cur[i], g).s;
    if (k === 1) next.bucket1 = w.scale > 0 ? w.b1 / w.scale : 0;
    if (k === 2) next.bucket2 = w.scale > 0 ? w.b2 / w.scale : 0;
    cur[i] = next;
  };

  /** Flat-rate pension step (closed form gross-up). */
  const pensionFlat = (i: number, tier: WithdrawalTier, k: 1 | 2 | 3, avail: number, rate: number, inLimit: boolean): number => {
    if (done() || avail <= EPS) return 0;
    const g = rate < 1 ? Math.min(avail, remaining / (1 - rate)) : 0;
    if (g <= EPS) return 0;
    pensionTake(i, g, k, inLimit);
    record(i, tier, g, g * rate);
    return g;
  };

  const tierCash = (): void => {
    for (const i of order) {
      const s = cur[i];
      if (done()) return;
      if (isPensionKind(s.kind) || s.kind === 'isa' || s.cash <= EPS) continue;
      const g = Math.min(s.cash, remaining);
      cur[i] = { ...s, cash: s.cash - g };
      record(i, 'cash', g, 0);
    }
  };

  const tierBucket1 = (): void => {
    for (const i of order) if (pw.has(i)) pensionFlat(i, 'bucket1', 1, pw.get(i)!.b1, 0, started);
  };

  const tierBucket2 = (): void => {
    for (const i of order) {
      if (!pw.has(i)) continue;
      const w = pw.get(i)!;
      const rate = y.options.retirementIncomeTaxRate * retirementIncomeReduction(w.yearIndex);
      pensionFlat(i, 'bucket2', 2, Math.min(w.b2, room(i)), rate, true);
    }
  };

  const tierBucket3 = (): void => {
    for (const i of order) {
      if (!pw.has(i)) continue;
      const cap = Math.max(0, TAX.pensionSeparateThreshold.value - totalB3);
      totalB3 += pensionFlat(i, 'bucket3', 3, Math.min(b3Of(i), room(i), cap), ageRate, true);
    }
  };

  const tierKr = (): void => {
    for (const i of order) {
      if (done()) return;
      if (cur[i].kind !== 'taxable_kr') continue;
      const taxOf = (g: number): number => TAX.krWithholding.value * takeFrom(cur[i], g).deferred;
      const g = solveGross(accountValue(cur[i]), (x) => x - taxOf(x), remaining);
      if (g <= EPS) continue;
      const tax = taxOf(g);
      cur[i] = takeFrom(cur[i], g).s;
      record(i, 'taxable_kr', g, tax);
    }
  };

  /** taxable_us: `deductionOnly` limits the sale to the remaining 2.5M deduction (gain ratio based). */
  const tierUs = (deductionOnly: boolean): void => {
    for (const i of order) {
      if (done()) return;
      const s = cur[i];
      if (s.kind !== 'taxable_us') continue;
      const value = accountValue(s);
      let avail = value;
      if (deductionOnly) {
        const hv = s.holdings.reduce((t, h) => t + h.value, 0);
        const gainRatio = hv > 0 ? s.holdings.reduce((t, h) => t + h.value - h.costBasis, 0) / hv : 0;
        const roomDed = Math.max(0, TAX.usCapGainsDeduction.value - s.realizedUsGainThisYear);
        if (gainRatio > 0) avail = Math.min(value, roomDed / gainRatio);
      }
      const prev = s.realizedUsGainThisYear;
      const taxOf = (g: number): { tax: number; gain: number } => {
        const { gain } = takeFrom(s, g);
        return { tax: usCapitalGainsTax(prev + gain) - usCapitalGainsTax(prev), gain };
      };
      const g = solveGross(avail, (x) => x - taxOf(x).tax, remaining);
      if (g <= EPS) continue;
      const { tax, gain } = taxOf(g);
      const next = takeFrom(s, g).s;
      cur[i] = {
        ...next,
        realizedUsGainThisYear: prev + gain,
        usTaxPrepaidThisYear: s.usTaxPrepaidThisYear + tax,
      };
      record(i, 'taxable_us', g, tax);
    }
  };

  /**
   * Extra in-limit bucket3 beyond the 15M separate-taxation threshold. Using it taxes the whole year's
   * in-limit b3 at the separate rate; the retroactive difference on earlier b3 is booked on these rows.
   */
  const tierBucket3Excess = (): void => {
    if (done()) return;
    const avails = order.filter((i) => pw.has(i)).map((i) => ({ i, a: Math.min(b3Of(i), room(i)) }));
    const pool = avails.reduce((t, x) => t + x.a, 0);
    const base = bucket3Tax(totalB3, y.age, y.options.lifeAnnuity);
    const extraTax = (G: number): number => bucket3Tax(totalB3 + G, y.age, y.options.lifeAnnuity) - base;
    // Amounts within the payout limit are 연금수령 by law: the whole in-limit pool is used before tier 8
    // even if that lowers net (the retroactive 16.5% can exceed the extra gross); tier 8 then covers the rest.
    const netOf = (x: number): number => x - extraTax(x);
    const G = pool <= EPS ? 0 : netOf(pool) <= remaining ? pool : solveGross(pool, netOf, remaining);
    if (G <= EPS) return;
    const tax = extraTax(G);
    let left = G;
    for (const { i, a } of avails) {
      if (left <= EPS) break;
      const g = Math.min(a, left);
      if (g <= EPS) continue;
      left -= g;
      pensionTake(i, g, 3, true);
      record(i, 'bucket3Excess', g, (tax * g) / G);
    }
    totalB3 += G;
  };

  /** 연금외수령: b2 at retirementIncomeTaxRate (100%), b3 at other-income rate; excluded from the 15M test. */
  const tierOverLimit = (): void => {
    for (const i of order) {
      if (!pw.has(i)) continue;
      pensionFlat(i, 'overLimit', 2, pw.get(i)!.b2, y.options.retirementIncomeTaxRate, false);
      pensionFlat(i, 'overLimit', 3, b3Of(i), TAX.otherIncomeRate.value, false);
    }
  };

  const tiers: (() => void)[] = started
    ? [tierCash, tierBucket1, tierBucket2, tierBucket3, () => tierUs(true), tierKr, () => tierUs(false),
      tierBucket3Excess, tierOverLimit]
    : [tierCash, tierBucket1, () => tierUs(true), tierKr, () => tierUs(false), tierOverLimit];
  for (const t of tiers) {
    if (done()) break;
    t();
  }

  const row: WithdrawalRow = {
    year: y.year, age: y.age, needNet, sources, shortfall: remaining > EPS ? remaining : 0,
  };
  return { states: cur, row, tax: totalTax };
}
