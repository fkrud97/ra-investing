import { describe, expect, it } from 'vitest';
import { liquidationValue, pensionBuckets } from '../valuation';
import { planYearWithdrawal } from '../withdrawal';
import { accountValue, initAccountState, type AccountState } from '../state';
import type { Account, Options } from '../types';
import { etfMap, makeAccount, makeEtf, voo } from './fixtures';

const kr = makeEtf({ id: 'kr' });
const etfs = etfMap(kr, voo);
const options: Options = {
  reinvestDistributions: true, reinvestTaxRefund: false, harvestUsGainsAnnually: false, lifeAnnuity: false,
  retirementIncomeTaxRate: 0.05, targetMonthlyWithdrawalReal: 0, showReal: false,
};
const Y = (age: number, o: { pensionStartAge?: number; calendarYear?: number; pensionStartCalendarYear?: number } = {}) => ({
  year: 1, age, pensionStartAge: o.pensionStartAge ?? 65, calendarYear: o.calendarYear ?? 2060,
  pensionStartCalendarYear: o.pensionStartCalendarYear ?? 2060, options, etfs,
});

const psAcc = (o: Partial<Account> = {}): Account =>
  makeAccount('pension_savings', [{ etfId: 'kr', weight: 1 }], { id: 'ps', initialBalance: 100_000_000, ...o });
const dcAcc = (o: Partial<Account> = {}): Account =>
  makeAccount('dc_irp', [{ etfId: 'kr', weight: 1 }], { id: 'dc', subtype: 'DC', initialBalance: 100_000_000, ...o });
const krAcc = (o: Partial<Account> = {}): Account =>
  makeAccount('taxable_kr', [{ etfId: 'kr', weight: 1 }], { id: 'tk', initialBalance: 50_000_000, ...o });
const init = (accts: Account[]): AccountState[] => accts.map((a) => initAccountState(a, etfs));

const sumGross = (r: ReturnType<typeof planYearWithdrawal>) => r.row.sources.reduce((t, s) => t + s.gross, 0);

describe('pensionBuckets', () => {
  it('1) value 5M, b1 4M, b2 4M -> scaled 2.5M/2.5M, b3 0', () => {
    const s: AccountState = { ...init([psAcc({ initialBalance: 5_000_000 })])[0], bucket1: 4_000_000, bucket2: 4_000_000 };
    const b = pensionBuckets(s);
    expect(b.b1).toBeCloseTo(2_500_000, 6);
    expect(b.b2).toBeCloseTo(2_500_000, 6);
    expect(b.b3).toBe(0);
  });
});

describe('planYearWithdrawal', () => {
  it('2) pension b3 only 100M, 65/65, need 9.45M -> bucket3 gross 10M tax 550k', () => {
    const accts = [psAcc()];
    const r = planYearWithdrawal(init(accts), accts, 9_450_000, Y(65));
    expect(r.row.sources).toHaveLength(1);
    expect(r.row.sources[0].tier).toBe('bucket3');
    expect(r.row.sources[0].gross).toBeCloseTo(10_000_000, 0);
    expect(r.row.sources[0].tax).toBeCloseTo(550_000, 0);
    expect(r.tax).toBeCloseTo(550_000, 0);
    expect(r.row.shortfall).toBeCloseTo(0, 0);
    expect(accountValue(r.states[0])).toBeCloseTo(90_000_000, 0);
  });

  it('3) payout limit: need 20M -> bucket3 12M, rest overLimit at 16.5%', () => {
    const accts = [psAcc()];
    const r = planYearWithdrawal(init(accts), accts, 20_000_000, Y(65));
    const b3 = r.row.sources.find((s) => s.tier === 'bucket3')!;
    const ol = r.row.sources.find((s) => s.tier === 'overLimit')!;
    expect(b3.gross).toBeCloseTo(12_000_000, 0);
    expect(b3.tax).toBeCloseTo(660_000, 0);
    expect(ol.gross).toBeCloseTo((20_000_000 - 11_340_000) / 0.835, 0);
    expect(ol.tax).toBeCloseTo(ol.gross * 0.165, 0);
    expect(r.row.sources.some((s) => s.tier === 'bucket3Excess')).toBe(false);
    expect(sumGross(r)).toBeCloseTo(12_000_000 + (20_000_000 - 11_340_000) / 0.835, 0);
  });

  it('4) after pension start, b3 before taxable_kr', () => {
    const accts = [krAcc(), psAcc()];
    const r = planYearWithdrawal(init(accts), accts, 5_000_000, Y(65));
    expect(r.row.sources.map((s) => [s.accountId, s.tier])).toEqual([['ps', 'bucket3']]);
    expect(accountValue(r.states[0])).toBeCloseTo(50_000_000, 6);
  });

  it('5) before pension start (60, start 65) -> taxable_kr only, tax 0', () => {
    const accts = [krAcc(), psAcc()];
    const r = planYearWithdrawal(init(accts), accts, 5_000_000, Y(60, { calendarYear: 2055 }));
    expect(r.row.sources).toHaveLength(1);
    expect(r.row.sources[0]).toMatchObject({ accountId: 'tk', tier: 'taxable_kr', tax: 0 });
    expect(r.row.sources[0].gross).toBeCloseTo(5_000_000, 0);
    expect(r.tax).toBe(0);
    expect(accountValue(r.states[1])).toBeCloseTo(100_000_000, 6);
  });

  it('6) before pension start with b1 2M -> bucket1 2M, then taxable_kr 3M', () => {
    const accts = [krAcc(), psAcc({ initialBucket1: 2_000_000 })];
    const r = planYearWithdrawal(init(accts), accts, 5_000_000, Y(60, { calendarYear: 2055 }));
    expect(r.row.sources.map((s) => [s.accountId, s.tier])).toEqual([['ps', 'bucket1'], ['tk', 'taxable_kr']]);
    expect(r.row.sources[0].gross).toBeCloseTo(2_000_000, 0);
    expect(r.row.sources[1].gross).toBeCloseTo(3_000_000, 0);
    expect(r.states[1].bucket1).toBeCloseTo(0, 0);
    expect(r.tax).toBe(0);
  });

  it('7) DC b2 100M, rate 5%, yearIndex 1, need 9.65M -> gross 10M tax 350k', () => {
    const accts = [dcAcc()];
    const r = planYearWithdrawal(init(accts), accts, 9_650_000, Y(65));
    expect(r.row.sources).toHaveLength(1);
    expect(r.row.sources[0].tier).toBe('bucket2');
    expect(r.row.sources[0].gross).toBeCloseTo(10_000_000, 0);
    expect(r.row.sources[0].tax).toBeCloseTo(350_000, 0);
    expect(r.states[0].bucket2).toBeCloseTo(90_000_000, 0);
  });

  it('8) 15M boundary: at boundary age rate; above it whole-year b3 taxed at 16.5%', () => {
    const accts = [psAcc({ initialBalance: 200_000_000, pensionYearOffset: 10 })];
    const at = planYearWithdrawal(init(accts), accts, 15_000_000 * 0.945, Y(65));
    expect(at.row.sources).toHaveLength(1);
    expect(at.row.sources[0].tier).toBe('bucket3');
    expect(at.row.sources[0].gross).toBeCloseTo(15_000_000, 0);
    expect(at.tax).toBeCloseTo(825_000, 0);

    const over = planYearWithdrawal(init(accts), accts, 20_000_000, Y(65));
    const tiers = over.row.sources.map((s) => s.tier);
    expect(tiers).toEqual(['bucket3', 'bucket3Excess']);
    const gross = sumGross(over);
    expect(over.tax).toBeCloseTo(gross * 0.165, 0);
    expect(gross - over.tax).toBeCloseTo(20_000_000, 0);
    expect(over.row.sources[0].tax).toBeCloseTo(825_000, 0);
  });

  it('8b) in-limit b3 beyond 15M is taken as 연금수령 (tier 7) before overLimit, even when its own net is negative', () => {
    // 130M, yearIndex 1 -> limit 15.6M; tier 3 stops at 15M, remaining 0.6M in-limit must be tier 7
    const accts = [psAcc({ initialBalance: 130_000_000 })];
    const r = planYearWithdrawal(init(accts), accts, 20_000_000, Y(65));
    expect(r.row.sources.map((s) => s.tier)).toEqual(['bucket3', 'bucket3Excess', 'overLimit']);
    const inLimit = r.row.sources.filter((s) => s.tier !== 'overLimit');
    const inLimitGross = inLimit.reduce((t, s) => t + s.gross, 0);
    const inLimitTax = inLimit.reduce((t, s) => t + s.tax, 0);
    expect(inLimitGross).toBeCloseTo(15_600_000, 0);
    expect(inLimitTax).toBeCloseTo(15_600_000 * 0.165, 0);
    const total = sumGross(r);
    expect(total).toBeCloseTo(20_000_000 / 0.835, 0);
    expect(total - r.tax).toBeCloseTo(20_000_000, 0);
    expect(r.tax).toBeCloseTo((20_000_000 / 0.835) * 0.165, 0);
    expect(r.row.shortfall).toBe(0);
  });

  it('loss scaling is not persisted: raw buckets shrink by withdrawn/scale so the scaled view stays consistent', () => {
    const accts = [psAcc({ initialBalance: 5_000_000 })];
    const s0 = init(accts);
    s0[0] = { ...s0[0], bucket1: 4_000_000, bucket2: 4_000_000 };
    const r = planYearWithdrawal(s0, accts, 1_000_000, Y(60, { calendarYear: 2055 }));
    // scale 5/8: 1M scaled b1 = 1.6M raw
    expect(r.states[0].bucket1).toBeCloseTo(2_400_000, 0);
    expect(r.states[0].bucket2).toBeCloseTo(4_000_000, 0);
    const b = pensionBuckets(r.states[0]);
    expect(b.b1).toBeCloseTo(1_500_000, 0);
    expect(b.b2).toBeCloseTo(2_500_000, 0);
    expect(b.b3).toBeCloseTo(0, 0);
  });

  it('9) loss-shrunk buckets never go negative', () => {
    const accts = [psAcc({ initialBalance: 5_000_000 }), krAcc({ initialBalance: 0 })];
    const s0 = init(accts);
    s0[0] = { ...s0[0], bucket1: 4_000_000, bucket2: 4_000_000 };
    const r = planYearWithdrawal(s0, accts, 4_000_000, Y(60, { calendarYear: 2055 }));
    const s = r.states[0];
    expect(s.bucket1).toBeGreaterThanOrEqual(0);
    expect(s.bucket2).toBeGreaterThanOrEqual(0);
    const b = pensionBuckets(s);
    expect(b.b1).toBeGreaterThanOrEqual(0);
    expect(b.b2).toBeGreaterThanOrEqual(0);
    expect(b.b3).toBeGreaterThanOrEqual(0);
    expect(r.row.sources[0]).toMatchObject({ tier: 'bucket1' });
    expect(r.row.sources[0].gross).toBeCloseTo(2_500_000, 0);
    // remaining 1.5M net from over-limit b2 at 5% (retirementIncomeTaxRate, 100%)
    expect(r.row.sources[1].tier).toBe('overLimit');
    expect(r.row.sources[1].gross).toBeCloseTo(1_500_000 / 0.95, 0);
    // draining everything: shortfall, still no negatives
    const all = planYearWithdrawal(s0, accts, 50_000_000, Y(60, { calendarYear: 2055 }));
    expect(all.row.shortfall).toBeGreaterThan(0);
    expect(accountValue(all.states[0])).toBeCloseTo(0, 0);
    expect(all.states[0].bucket1).toBeGreaterThanOrEqual(-1e-6);
    expect(all.states[0].bucket2).toBeGreaterThanOrEqual(-1e-6);
  });

  it('does not mutate inputs and reports needNet', () => {
    const accts = [krAcc(), psAcc()];
    const s0 = init(accts);
    const snap = JSON.stringify(s0);
    const r = planYearWithdrawal(s0, accts, 5_000_000, Y(65));
    expect(JSON.stringify(s0)).toBe(snap);
    expect(r.row.needNet).toBe(5_000_000);
  });

  it('taxable_us: tax-free tier up to remaining 2.5M deduction, rest taxed immediately and prepaid', () => {
    const us = makeAccount('taxable_us', [{ etfId: 'voo', weight: 1 }], {
      id: 'us', initialBalance: 20_000_000, initialCostBasis: 10_000_000,
    });
    const accts = [us];
    const r = planYearWithdrawal(init(accts), accts, 8_000_000, Y(60, { calendarYear: 2055 }));
    // gain ratio 0.5 -> first 5M gross realizes 2.5M gain tax-free
    const tiers = r.row.sources.map((s) => [s.tier, Math.round(s.gross)]);
    expect(tiers[0]).toEqual(['taxable_us', 5_000_000]);
    const rest = r.row.sources[1];
    expect(rest.tier).toBe('taxable_us');
    // net = g - 0.5*g*0.22 = 3M
    expect(rest.gross).toBeCloseTo(3_000_000 / 0.89, 0);
    expect(rest.tax).toBeCloseTo((3_000_000 / 0.89) * 0.11, 0);
    expect(r.states[0].realizedUsGainThisYear).toBeCloseTo(2_500_000 + (3_000_000 / 0.89) * 0.5, 0);
    expect(r.states[0].usTaxPrepaidThisYear).toBeCloseTo(rest.tax, 6);
  });
});

describe('liquidationValue', () => {
  const ctx = { age: 60, pensionStartAge: 65, options };
  it('10) taxable_kr value 1.12M deferred 120k -> 1,101,520', () => {
    const s: AccountState = {
      ...init([krAcc({ initialBalance: 0 })])[0],
      holdings: [{ etfId: 'kr', value: 1_120_000, costBasis: 1_000_000, deferredTaxable: 120_000 }],
    };
    expect(liquidationValue(s, ctx)).toBeCloseTo(1_101_520, 6);
  });
  it('pension: b1 + b2*(1-rate*0.7) + b3*(1-age rate at pension start)', () => {
    const s: AccountState = { ...init([psAcc({ initialBalance: 10_000_000 })])[0], bucket1: 1_000_000, bucket2: 2_000_000 };
    expect(liquidationValue(s, ctx)).toBeCloseTo(1_000_000 + 2_000_000 * (1 - 0.035) + 7_000_000 * 0.945, 6);
  });
  it('taxable_us: unrealized gain taxed after deduction', () => {
    const s = initAccountState(makeAccount('taxable_us', [{ etfId: 'voo', weight: 1 }], {
      initialBalance: 10_000_000, initialCostBasis: 4_500_000,
    }), etfs);
    expect(liquidationValue(s, ctx)).toBeCloseTo(10_000_000 - 3_000_000 * 0.22, 6);
  });
  it('isa: settlement tax on taxable income above exemption', () => {
    const s: AccountState = {
      ...initAccountState(makeAccount('isa', [{ etfId: 'kr', weight: 1 }], { initialBalance: 10_000_000 }), etfs),
      isaTaxableIncome: 3_000_000,
    };
    expect(liquidationValue(s, ctx)).toBeCloseTo(10_000_000 - 1_000_000 * 0.099, 6);
  });
});
