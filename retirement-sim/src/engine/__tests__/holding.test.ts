import { describe, expect, it } from 'vitest';
import { buy, distributionGross, growHolding, isDistributionMonth, monthlyPriceGrowth, sell } from '../holding';
import { makeEtf } from './fixtures';

describe('holding', () => {
  it('monthlyPriceGrowth', () => {
    expect(monthlyPriceGrowth(makeEtf({ expectedReturn: 0.1, totalFee: 0, expectedYield: 0 }))).toBeCloseTo(1.1 ** (1 / 12) - 1, 12);
    expect(monthlyPriceGrowth(makeEtf({ expectedReturn: 0.12, totalFee: 0.01, expectedYield: 0.04 }))).toBeCloseTo(1.07 ** (1 / 12) - 1, 12);
    expect(monthlyPriceGrowth(makeEtf({ isTR: true, expectedReturn: 0.12, totalFee: 0.01, expectedYield: 0.04 }))).toBeCloseTo(1.11 ** (1 / 12) - 1, 12);
  });
  it('growHolding accrues deferred taxable (non-TR) and TR yield part', () => {
    const e = makeEtf({ expectedReturn: 0.12, totalFee: 0, expectedYield: 0, taxableGainRatio: 0.5 });
    const h = growHolding({ etfId: 'x', value: 1000, costBasis: 1000, deferredTaxable: 0 }, e);
    expect(h.value).toBeCloseTo(1000 * 1.12 ** (1 / 12), 8);
    expect(h.deferredTaxable).toBeCloseTo((h.value - 1000) * 0.5, 8);
    expect(h.costBasis).toBe(1000);
  });
  it('isDistributionMonth', () => {
    expect(isDistributionMonth('quarterly', 3)).toBe(true);
    expect(isDistributionMonth('quarterly', 4)).toBe(false);
    expect(isDistributionMonth('quarterly', 4, [1, 4, 7, 10])).toBe(true);
    expect(isDistributionMonth('monthly', 5)).toBe(true);
    expect(isDistributionMonth('semiannual', 6)).toBe(true);
    expect(isDistributionMonth('semiannual', 7)).toBe(false);
    expect(isDistributionMonth('annual', 12)).toBe(true);
    expect(isDistributionMonth('annual', 1)).toBe(false);
    expect(isDistributionMonth('none', 12)).toBe(false);
  });
  it('distributionGross', () => {
    const h = { etfId: 'x', value: 1_200_000, costBasis: 0, deferredTaxable: 0 };
    expect(distributionGross(h, makeEtf({ distributionFreq: 'monthly', expectedYield: 0.12 }), 5)).toBeCloseTo(12_000, 6);
    expect(distributionGross(h, makeEtf({ distributionFreq: 'quarterly', expectedYield: 0.12 }), 3)).toBeCloseTo(36_000, 6);
    expect(distributionGross(h, makeEtf({ distributionFreq: 'quarterly', expectedYield: 0.12 }), 4)).toBe(0);
    expect(distributionGross(h, makeEtf({ distributionFreq: 'quarterly', expectedYield: 0.12, distributionMonths: [1, 7] }), 7)).toBeCloseTo(72_000, 6);
    expect(distributionGross(h, makeEtf({ distributionFreq: 'monthly', isTR: true }), 5)).toBe(0);
  });
  it('buy / sell proportional', () => {
    const h = buy({ etfId: 'x', value: 100, costBasis: 100, deferredTaxable: 0 }, 50);
    expect(h).toMatchObject({ value: 150, costBasis: 150 });
    const r = sell({ etfId: 'x', value: 1_000_000, costBasis: 600_000, deferredTaxable: 200_000 }, 500_000);
    expect(r.basisSold).toBeCloseTo(300_000, 6);
    expect(r.deferredSold).toBeCloseTo(100_000, 6);
    expect(r.h).toMatchObject({ value: 500_000 });
    expect(r.h.costBasis).toBeCloseTo(300_000, 6);
    expect(r.h.deferredTaxable).toBeCloseTo(100_000, 6);
  });
});
