import { describe, expect, it } from 'vitest';
import { accountValue, initAccountState } from '../state';
import { cd, etfMap, makeAccount, nasdaq } from './fixtures';

const m = etfMap(nasdaq, cd);
describe('initAccountState', () => {
  it('splits balance by weight and cost basis proportionally', () => {
    const a = makeAccount('taxable_kr', [{ etfId: 'nasdaq', weight: 0.6 }, { etfId: cd.id, weight: 0.4 }],
      { initialBalance: 1_000_000, initialCostBasis: 800_000 });
    const s = initAccountState(a, m);
    expect(s.holdings.map((h) => [h.etfId, h.value, h.costBasis])).toEqual([['nasdaq', 600_000, 480_000], [cd.id, 400_000, 320_000]]);
    expect(accountValue(s)).toBe(1_000_000);
    expect(s.isaStartMonth).toBe(0);
    expect(s.pensionYearOffset).toBe(0);
  });
  it('unknown etf share and unallocated weight go to cash', () => {
    const a = makeAccount('isa', [{ etfId: 'nasdaq', weight: 0.5 }, { etfId: 'ghost', weight: 0.3 }],
      { initialBalance: 1_000_000, isaElapsedMonths: 10, initialIsaTaxableIncome: 5 });
    const s = initAccountState(a, m);
    expect(s.holdings).toHaveLength(1);
    expect(s.cash).toBeCloseTo(500_000, 6);
    expect(accountValue(s)).toBeCloseTo(1_000_000, 6);
    expect(s.isaStartMonth).toBe(-10);
    expect(s.isaTaxableIncome).toBe(5);
  });
  it('buckets', () => {
    const dc = initAccountState(makeAccount('dc_irp', [], { subtype: 'DC', initialBalance: 700, initialBucket1: 9 }), m);
    expect([dc.bucket1, dc.bucket2, dc.cash]).toEqual([0, 700, 700]);
    const irp = initAccountState(makeAccount('dc_irp', [], { subtype: 'IRP', initialBalance: 700, initialBucket1: 100, initialBucket2: 200, pensionYearOffset: 3 }), m);
    expect([irp.bucket1, irp.bucket2, irp.pensionYearOffset]).toEqual([100, 200, 3]);
    const ps = initAccountState(makeAccount('pension_savings', []), m);
    expect([ps.bucket1, ps.bucket2]).toEqual([0, 0]);
  });
});

describe('initAccountState counters', () => {
  it('annual counters start at 0', () => {
    const s = initAccountState(makeAccount('isa', []), m);
    expect([s.realizedUsGainThisYear, s.personalContribThisYear, s.isaConversionThisYear]).toEqual([0, 0, 0]);
  });
});
