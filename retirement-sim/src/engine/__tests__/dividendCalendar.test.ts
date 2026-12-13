import { describe, expect, it } from 'vitest';
import { distributionCalendar } from '../dividendCalendar';
import { makeEtf } from './fixtures';

describe('distributionCalendar', () => {
  it('monthly 12% yield: gross 120,000 per month, taxable_kr net 101,520, isa net 120,000', () => {
    const etf = makeEtf({ distributionFreq: 'monthly', expectedYield: 0.12, taxFreeRatio: 0 });
    const cells = distributionCalendar(etf, 12_000_000, ['taxable_kr', 'isa']);
    expect(cells).toHaveLength(12);
    expect(cells.map((c) => c.month)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    for (const c of cells) {
      expect(c.gross).toBeCloseTo(120_000, 6);
      expect(c.netByKind.taxable_kr).toBeCloseTo(101_520, 6);
      expect(c.netByKind.isa).toBeCloseTo(120_000, 6);
    }
  });

  it('covered call taxFreeRatio 0.8: gross 100,000 -> taxable_kr net 96,920', () => {
    const etf = makeEtf({ distributionFreq: 'monthly', expectedYield: 0.1, taxFreeRatio: 0.8 });
    const c = distributionCalendar(etf, 12_000_000, ['taxable_kr'])[0];
    expect(c.gross).toBeCloseTo(100_000, 6);
    expect(c.netByKind.taxable_kr).toBeCloseTo(96_920, 6);
  });

  it('quarterly months [1,4,7,10] pay only in those months', () => {
    const etf = makeEtf({ distributionFreq: 'quarterly', distributionMonths: [1, 4, 7, 10], expectedYield: 0.04 });
    const cells = distributionCalendar(etf, 10_000_000, ['isa']);
    expect(cells.filter((c) => c.gross > 0).map((c) => c.month)).toEqual([1, 4, 7, 10]);
    expect(cells[0].gross).toBeCloseTo(100_000, 6);
  });

  it('US ETF: only taxable_us holds it, net = gross * 0.85', () => {
    const etf = makeEtf({ listing: 'US', distributionFreq: 'monthly', expectedYield: 0.12 });
    const c = distributionCalendar(etf, 12_000_000, ['taxable_kr', 'taxable_us'])[0];
    expect(Object.keys(c.netByKind)).toEqual(['taxable_us']);
    expect(c.netByKind.taxable_us).toBeCloseTo(c.gross * 0.85, 6);
  });

  it('TR / no-distribution ETF yields zero gross', () => {
    const etf = makeEtf({ isTR: true, distributionFreq: 'none' });
    expect(distributionCalendar(etf, 1_000_000, ['isa']).every((c) => c.gross === 0)).toBe(true);
  });
});
