import { describe, expect, it } from 'vitest';
import { REGULATION_PRESETS } from '../../config/regulation';
import { allocationMetrics, canHold, effectiveClass, suggestSafeAlternative, validateAllocation } from '../accountRules';
import type { HoldingTarget } from '../types';
import { bondmix50, bondmix51, cd, etfMap, lev, makeAccount, nasdaq, tdf, voo } from './fixtures';

const reg = REGULATION_PRESETS[0];
const m = etfMap(nasdaq, bondmix50, bondmix51, tdf, cd, voo, lev);
const dc = (h: HoldingTarget[]) => makeAccount('dc_irp', h);
const isa = (h: HoldingTarget[]) => makeAccount('isa', h);

describe('canHold', () => {
  it('applies account rules', () => {
    expect(canHold(voo, 'dc_irp').ok).toBe(false); expect(canHold(voo, 'isa').ok).toBe(false);
    expect(canHold(voo, 'taxable_us').ok).toBe(true); expect(canHold(nasdaq, 'taxable_us').ok).toBe(false);
    expect(canHold(nasdaq, 'taxable_kr').ok).toBe(true); expect(canHold(voo, 'taxable_kr').ok).toBe(false);
    expect(canHold(lev, 'pension_savings').ok).toBe(false); expect(canHold(lev, 'isa').ok).toBe(true);
    expect(canHold(lev, 'dc_irp').ok).toBe(false);
    expect(canHold(voo, 'dc_irp').reason).toBeTruthy();
  });
  it('blocks derivative>40% and excluded in dc_irp, respects allowedAccounts', () => {
    expect(canHold({ ...nasdaq, derivativeRiskOver40: true }, 'dc_irp').ok).toBe(false);
    expect(canHold({ ...nasdaq, pensionClass: 'excluded' }, 'dc_irp').ok).toBe(false);
    expect(canHold({ ...nasdaq, allowedAccounts: ['isa'] }, 'taxable_kr').ok).toBe(false);
  });
});

describe('effectiveClass', () => {
  it('classifies', () => {
    expect(effectiveClass(bondmix50, reg)).toBe('safe'); expect(effectiveClass(bondmix51, reg)).toBe('risky');
    expect(effectiveClass(tdf, reg)).toBe('safe'); expect(effectiveClass(tdf, { ...reg, tdfAsSafe: false })).toBe('risky');
    expect(effectiveClass(bondmix50, { ...reg, safeMixEquityCap: 0.4 })).toBe('risky');
    expect(effectiveClass(cd, reg)).toBe('safe'); expect(effectiveClass(nasdaq, reg)).toBe('risky');
  });
});

describe('allocationMetrics', () => {
  it('computes weights', () => {
    const r = allocationMetrics([{ etfId: 'nasdaq', weight: 0.7 }, { etfId: 'bondmix50', weight: 0.3 }], m, reg);
    expect(r.riskyWeight).toBeCloseTo(0.7); expect(r.safeWeight).toBeCloseTo(0.3);
    expect(r.equityExposure).toBeCloseTo(0.85); expect(r.weightSum).toBeCloseTo(1);
  });
});

describe('validateAllocation', () => {
  it('flags risk cap with suggestion', () => {
    const v = validateAllocation(dc([{ etfId: 'nasdaq', weight: 0.8 }, { etfId: 'bondmix50', weight: 0.2 }]), m, reg);
    expect(v.ok).toBe(false); expect(v.issues[0].code).toBe('RISK_CAP_EXCEEDED');
    expect(v.suggestion).toHaveLength(2);
    expect(v.suggestion![0].weight).toBeCloseTo(0.7); expect(v.suggestion![1].weight).toBeCloseTo(0.3);
  });
  it('exactly 70% is ok', () => {
    expect(validateAllocation(dc([{ etfId: 'nasdaq', weight: 0.7 }, { etfId: cd.id, weight: 0.3 }]), m, reg).ok).toBe(true);
  });
  it('isa has no cap; weight sum / empty / not allowed / reclassified', () => {
    expect(validateAllocation(isa([{ etfId: 'nasdaq', weight: 1 }]), m, reg).ok).toBe(true);
    expect(validateAllocation(isa([{ etfId: 'nasdaq', weight: 0.5 }]), m, reg).issues.map((i) => i.code)).toContain('WEIGHT_SUM');
    expect(validateAllocation(isa([]), m, reg).issues.map((i) => i.code)).toContain('EMPTY_HOLDINGS');
    expect(validateAllocation(isa([{ etfId: 'voo', weight: 1 }]), m, reg).issues.map((i) => i.code)).toContain('NOT_ALLOWED');
    const r = validateAllocation(dc([{ etfId: 'bondmix51', weight: 0.3 }, { etfId: cd.id, weight: 0.7 }]), m, reg);
    expect(r.issues.map((i) => i.code)).toContain('MIX_RECLASSIFIED');
    expect(r.ok).toBe(true);
  });
});

describe('suggestSafeAlternative', () => {
  it('adds default safe when none held', () => {
    const s = suggestSafeAlternative([{ etfId: 'nasdaq', weight: 1 }], m, reg);
    expect(s).toHaveLength(2);
    expect(s[0].etfId).toBe('nasdaq'); expect(s[0].weight).toBeCloseTo(0.7);
    expect(s[1].etfId).toBe('kodex-cd-rate-active'); expect(s[1].weight).toBeCloseTo(0.3);
  });
  it('returns unchanged when within cap', () => {
    const h = [{ etfId: 'nasdaq', weight: 0.5 }];
    expect(suggestSafeAlternative(h, m, reg)).toEqual(h);
  });
});
