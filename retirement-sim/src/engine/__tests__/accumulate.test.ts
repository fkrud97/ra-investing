import { describe, expect, it } from 'vitest';
import { allocateContribution, forceRebalance, growAndDistribute } from '../accumulate';
import type { HoldingState } from '../holding';
import type { AccountState } from '../state';
import type { Etf } from '../types';
import { cd, makeCtx, makeEtf, nasdaq, runMonths } from './fixtures';

const H = (etfId: string, value: number, costBasis = value): HoldingState => ({ etfId, value, costBasis, deferredTaxable: 0 });
const S = (kind: AccountState['kind'], holdings: HoldingState[], cash = 0): AccountState => ({
  id: 'a', kind, cash, holdings, bucket1: 0, bucket2: 0, isaStartMonth: 0, isaTaxableIncome: 0,
  pensionYearOffset: 0, realizedUsGainThisYear: 0, personalContribThisYear: 0, isaConversionThisYear: 0,
  usTaxPrepaidThisYear: 0,
});
const flat = (o: Partial<Etf> = {}) => makeEtf({ id: 'f', expectedReturn: 0.1, totalFee: 0, expectedYield: 0, ...o });
const mdist = (o: Partial<Etf> = {}) => flat({ expectedReturn: 0.12, expectedYield: 0.12, distributionFreq: 'monthly', ...o });
const val = (s: AccountState, id: string) => s.holdings.find((h) => h.etfId === id)!.value;

describe('growAndDistribute', () => {
  it('1 growth only', () => {
    const e = flat();
    const s = runMonths(S('taxable_kr', [H('f', 1_000_000)]), 12, makeCtx([e]));
    expect(s.holdings[0].value).toBeCloseTo(1_100_000, 4);
  });
  it('2 monthly distribution reinvested after withholding (taxable_kr)', () => {
    const e = mdist();
    const s = runMonths(S('taxable_kr', [H('f', 1_000_000)]), 12, makeCtx([e]));
    expect(s.holdings[0].value).toBeCloseTo(1e6 * (1 + 0.01 * (1 - 0.154)) ** 12, 2);
  });
  it('3 pension no tax', () => {
    const s = runMonths(S('pension_savings', [H('f', 1_000_000)]), 12, makeCtx([mdist()]));
    expect(s.holdings[0].value).toBeCloseTo(1e6 * 1.01 ** 12, 2);
  });
  it('4 reinvest off goes to cash', () => {
    const s = runMonths(S('taxable_kr', [H('f', 1_000_000)]), 12, makeCtx([mdist()], {}, { reinvestDistributions: false }));
    expect(s.holdings[0].value).toBeCloseTo(1_000_000, 2);
    expect(s.cash).toBeCloseTo(101_520, 2);
  });
  it('5 taxFreeRatio', () => {
    const s = runMonths(S('taxable_kr', [H('f', 1_000_000)]), 12, makeCtx([mdist({ taxFreeRatio: 0.5 })]));
    expect(s.holdings[0].value).toBeCloseTo(1e6 * (1 + 0.01 * (1 - 0.077)) ** 12, 2);
  });
  it('6 TR accrues deferredTaxable', () => {
    const e = flat({ isTR: true, expectedReturn: 0.12, expectedYield: 0.12, taxableGainRatio: 0, taxFreeRatio: 0 });
    const s = runMonths(S('taxable_kr', [H('f', 1_000_000)]), 12, makeCtx([e]));
    expect(s.holdings[0].value).toBeCloseTo(1_120_000, 0);
    expect(s.holdings[0].deferredTaxable).toBeCloseTo(120_000, 0);
  });
  it('returns gross, tax and taxableKrDistribution', () => {
    const r = growAndDistribute(S('taxable_kr', [H('f', 1_000_000)]), makeCtx([mdist({ taxFreeRatio: 0.5 })]));
    expect(r.distributionsGross).toBeCloseTo(10_000, 6);
    expect(r.tax).toBeCloseTo(770, 6);
    expect(r.taxableKrDistribution).toBeCloseTo(5_000, 6);
    expect(growAndDistribute(S('isa', [H('f', 1_000_000)]), makeCtx([mdist()])).taxableKrDistribution).toBe(0);
  });
  it('ISA accumulates taxable income (price gain, loss, distribution)', () => {
    const up = flat({ expectedReturn: 0.12, taxableGainRatio: 0.5 });
    const r = growAndDistribute(S('isa', [H('f', 1_000_000)]), makeCtx([up]));
    expect(r.s.isaTaxableIncome).toBeCloseTo((r.s.holdings[0].value - 1_000_000) * 0.5, 6);
    expect(r.s.holdings[0].deferredTaxable).toBe(0);
    const down = flat({ expectedReturn: -0.12, taxableGainRatio: 1 });
    expect(growAndDistribute(S('isa', [H('f', 1_000_000)]), makeCtx([down])).s.isaTaxableIncome).toBeLessThan(0);
    const d = mdist({ taxableGainRatio: 0, taxFreeRatio: 0.5 });
    const rd = growAndDistribute(S('isa', [H('f', 1_000_000)]), makeCtx([d]));
    expect(rd.tax).toBe(0);
    expect(rd.s.isaTaxableIncome).toBeCloseTo(5_000, 6);
  });
  it('does not mutate input', () => {
    const s = S('taxable_kr', [H('f', 1_000_000)]);
    const snap = JSON.stringify(s);
    growAndDistribute(s, makeCtx([mdist()]));
    expect(JSON.stringify(s)).toBe(snap);
  });
});

describe('allocateContribution', () => {
  const risky = flat({ id: 'r' });
  const safe = flat({ id: 's', category: '금리형', pensionClass: 'safe', equityRatio: 0 });
  const etfs = [risky, safe, cd, nasdaq];
  it('8 blockNewBuys sends all to safe when over cap', () => {
    const s = S('dc_irp', [H('r', 800_000), H('s', 200_000)]);
    const out = allocateContribution(s, [{ etfId: 'r', weight: 0.7 }, { etfId: 's', weight: 0.3 }], 100_000, makeCtx(etfs));
    expect(val(out, 'r')).toBe(800_000);
    expect(val(out, 's')).toBe(300_000);
  });
  it('9 not triggered within cap', () => {
    const s = S('dc_irp', [H('r', 600_000), H('s', 400_000)]);
    const out = allocateContribution(s, [{ etfId: 'r', weight: 0.7 }, { etfId: 's', weight: 0.3 }], 100_000, makeCtx(etfs));
    expect(val(out, 'r')).toBeCloseTo(670_000, 6);
    expect(val(out, 's')).toBeCloseTo(430_000, 6);
    expect(out.holdings.find((h) => h.etfId === 'r')!.costBasis).toBeCloseTo(670_000, 6);
  });
  it('adds default safe etf when no safe target; cash when absent', () => {
    const s = S('dc_irp', [H('r', 800_000), H('s', 200_000)]);
    const out = allocateContribution(s, [{ etfId: 'r', weight: 1 }], 100_000, makeCtx(etfs));
    expect(val(out, cd.id)).toBe(100_000);
    const out2 = allocateContribution(s, [{ etfId: 'r', weight: 1 }], 100_000, makeCtx([risky, safe]));
    expect(out2.cash).toBe(100_000);
  });
  it('11 no holdings -> cash; weight shortfall -> cash; input unchanged', () => {
    const s = S('taxable_kr', []);
    expect(allocateContribution(s, [], 50_000, makeCtx(etfs)).cash).toBe(50_000);
    const out = allocateContribution(s, [{ etfId: 'r', weight: 0.5 }, { etfId: 'ghost', weight: 0.2 }], 100_000, makeCtx(etfs));
    expect(val(out, 'r')).toBeCloseTo(50_000, 6);
    expect(out.cash).toBeCloseTo(50_000, 6);
    expect(s.cash).toBe(0);
    expect(s.holdings).toHaveLength(0);
  });
  it('non-DC accounts are not blocked', () => {
    const s = S('pension_savings', [H('r', 800_000), H('s', 200_000)]);
    const out = allocateContribution(s, [{ etfId: 'r', weight: 0.7 }, { etfId: 's', weight: 0.3 }], 100_000, makeCtx(etfs));
    expect(val(out, 'r')).toBeCloseTo(870_000, 6);
  });
});

describe('forceRebalance', () => {
  const risky = flat({ id: 'r' });
  const safe = flat({ id: 's', category: '금리형', pensionClass: 'safe', equityRatio: 0 });
  it('10 sells risky down to cap and buys safe', () => {
    const s = S('dc_irp', [H('r', 800_000), H('s', 200_000)]);
    const out = forceRebalance(s, [{ etfId: 'r', weight: 0.7 }, { etfId: 's', weight: 0.3 }], makeCtx([risky, safe]));
    expect(val(out, 'r')).toBeCloseTo(700_000, 6);
    expect(val(out, 's')).toBeCloseTo(300_000, 6);
  });
  it('only risky targets: excess goes to cash and a second call is a no-op', () => {
    const s = S('dc_irp', [H('r', 800_000), H('s', 200_000)]);
    const ctx = makeCtx([risky, safe]);
    const once = forceRebalance(s, [{ etfId: 'r', weight: 1 }], ctx);
    expect(val(once, 'r')).toBeCloseTo(700_000, 6);
    expect(once.cash).toBeCloseTo(100_000, 6);
    expect(forceRebalance(once, [{ etfId: 'r', weight: 1 }], ctx)).toEqual(once);
  });
  it('noop within cap', () => {
    const s = S('dc_irp', [H('r', 600_000), H('s', 400_000)]);
    expect(forceRebalance(s, [], makeCtx([risky, safe]))).toEqual(s);
  });
});
