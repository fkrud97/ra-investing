import { describe, expect, it } from 'vitest';
import { INPUT_BOUNDS, inRange } from '../../engine/bounds';
import {
  NPS_START_AGE_TABLE, RECOMMENDATIONS, RATE_RECOMMENDATIONS, npsStartAge, recommendedPensionStartAge,
} from '../recommendations';

describe('recommendations', () => {
  it('has the research values', () => {
    expect(RECOMMENDATIONS.retirementAge.value).toBe(60);
    expect(RECOMMENDATIONS.endAge.value).toBe(90);
    expect(RECOMMENDATIONS.endAge.conservativeValue).toBe(95);
    expect(RECOMMENDATIONS.inflation.value).toBe(0.02);
    expect(RECOMMENDATIONS.salaryGrowth.value).toBe(0.03);
    expect(RECOMMENDATIONS.contributionGrowth.value).toBe(0.03);
    expect(RECOMMENDATIONS.retirementIncomeTaxRate.value).toBe(0.04);
  });

  it('values are within INPUT_BOUNDS', () => {
    for (const k of ['retirementAge', 'pensionStartAge', 'endAge'] as const) {
      expect(inRange(RECOMMENDATIONS[k].value, INPUT_BOUNDS.age)).toBe(true);
    }
    expect(inRange(RECOMMENDATIONS.endAge.conservativeValue!, INPUT_BOUNDS.age)).toBe(true);
    for (const k of ['inflation', 'salaryGrowth', 'contributionGrowth'] as const) {
      expect(inRange(RECOMMENDATIONS[k].value, INPUT_BOUNDS.rate)).toBe(true);
    }
    expect(inRange(RECOMMENDATIONS.retirementIncomeTaxRate.value, INPUT_BOUNDS.fraction)).toBe(true);
  });

  it('every recommendation carries basis, asOf, verified and assumption flags', () => {
    for (const r of Object.values(RECOMMENDATIONS)) {
      expect(r.basis.length).toBeGreaterThan(0);
      expect(r.asOf).toBe('2026-12-14');
      expect(typeof r.verified).toBe('boolean');
      expect(typeof r.isAssumption).toBe('boolean');
      expect(Array.isArray(r.sources)).toBe(true);
    }
    expect(RECOMMENDATIONS.retirementAge.verified).toBe(true);
    expect(RECOMMENDATIONS.retirementAge.isAssumption).toBe(false);
    expect(RECOMMENDATIONS.retirementAge.detail).toMatch(/65/);
    expect(RECOMMENDATIONS.contributionGrowth.sources).toEqual([]);
    for (const k of ['inflation', 'salaryGrowth', 'contributionGrowth', 'retirementIncomeTaxRate'] as const) {
      expect(RECOMMENDATIONS[k].isAssumption).toBe(true);
      expect(RECOMMENDATIONS[k].verified).toBe(false);
    }
    expect(RATE_RECOMMENDATIONS).toEqual(['inflation', 'salaryGrowth', 'contributionGrowth', 'retirementIncomeTaxRate']);
  });

  it('pension start age = max(55, retirement age)', () => {
    expect(recommendedPensionStartAge(60)).toBe(60);
    expect(recommendedPensionStartAge(50)).toBe(55);
    expect(recommendedPensionStartAge(55)).toBe(55);
  });

  it('국민연금 노령연금 개시 나이 by birth year', () => {
    expect(NPS_START_AGE_TABLE).toHaveLength(5);
    expect(npsStartAge(1953)).toBe(61);
    expect(npsStartAge(1960)).toBe(62);
    expect(npsStartAge(1964)).toBe(63);
    expect(npsStartAge(1968)).toBe(64);
    expect(npsStartAge(1991)).toBe(65);
    expect(npsStartAge(1950)).toBeNull();
  });
});
