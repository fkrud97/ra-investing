import { describe, expect, it } from 'vitest';
import {
  buildEtfMap, canHold, compareScenarios, effectiveClass, parseScenario, simulate, solveMaxWithdrawal,
  validateAllocation, validateScenario,
} from '../../engine';
import { REGULATION_PRESETS } from '../../config/regulation';
import { defaultScenario } from '../defaultScenario';
import { ETF_PRESETS } from '../presets';
import raw from '../etfPresets.json';
import { EtfSchema } from '../../engine/schema';

const IDS = `tiger-us-nasdaq100, tiger-us-sp500, kodex-us-sp500, tiger-us-dividend-dowjones, sol-us-dividend-dowjones, tiger-us-phil-semicon, kodex-200, rise-large-high-div10-tr, sol-korea-high-div, kodex-us-div-covered-call-active, kodex-200-target-weekly-cc, kodex-fin-high-div-top10-target-weekly-cc, kodex-200-ust-mixed50, ace-us-sp500-ust-mixed50-active, ace-us-nasdaq100-ust-mixed50-active, tiger-us-tech-top10-bond-mixed, tiger-us-sp500-ust-mixed50, kodex-samsung-skhynix-bond-mixed50, rise-samsung-skhynix-bond-mixed50, kodex-samsung-bond-mixed, kodex-aggregate-bond-aa-active, ace-us-30y-ust-active-h, tiger-short-msb, kodex-short-bond-plus, kodex-cd-rate-active, kodex-kofr-rate-active, kodex-money-market-active, tiger-money-market-active, kodex-tdf2050-active, voo, qqq, schd, jepi, tlt, sgov, soxl`
  .split(',').map((s) => s.trim());

const reg = REGULATION_PRESETS.find((r) => r.id === 'current-2026-12')!;
const map = buildEtfMap(ETF_PRESETS, defaultScenario);

describe('ETF presets', () => {
  it('all pass EtfSchema, ids unique and equal to the fixed list', () => {
    for (const e of raw) expect(EtfSchema.safeParse(e).success).toBe(true);
    const ids = ETF_PRESETS.map((e) => e.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(new Set(ids)).toEqual(new Set(IDS));
  });
  it('US-listed are taxable_us only with zero taxable gain ratio', () => {
    for (const e of ETF_PRESETS.filter((x) => x.listing === 'US')) {
      expect(e.allowedAccounts).toEqual(['taxable_us']);
      expect(e.taxableGainRatio).toBe(0);
    }
  });
  it('safe bond-mix has equityRatio <= 0.5', () => {
    for (const e of ETF_PRESETS.filter((x) => x.category === '채권혼합' && x.pensionClass === 'safe')) {
      expect(e.equityRatio).toBeLessThanOrEqual(0.5);
    }
  });
  it('soxl excluded and leveraged', () => {
    const s = ETF_PRESETS.find((e) => e.id === 'soxl')!;
    expect(s.pensionClass).toBe('excluded');
    expect(s.isLeveraged).toBe(true);
  });
  it('default safe ETF exists and is effectively safe', () => {
    const c = ETF_PRESETS.find((e) => e.id === 'kodex-cd-rate-active')!;
    expect(effectiveClass(c, reg)).toBe('safe');
  });
  it('distribution schedule merged', () => {
    const e = ETF_PRESETS.find((x) => x.id === 'tiger-us-sp500')!;
    expect(e.distributionMonths).toEqual([1, 4, 7, 10]);
    expect(e.distributionSchedule?.recordDayRule).toBeTruthy();
    expect(e as unknown as Record<string, unknown>).not.toHaveProperty('recentDistributions');
  });
});

describe('default scenario', () => {
  it('parses and validates', () => {
    expect(parseScenario(JSON.parse(JSON.stringify(defaultScenario))).ok).toBe(true);
    const v = validateScenario(defaultScenario, map, reg);
    expect(v.errors).toEqual([]);
  });
  it('all holdings holdable; DC allocation ok', () => {
    for (const a of defaultScenario.accounts) {
      for (const h of a.holdings) {
        expect(map.has(h.etfId)).toBe(true);
        expect(canHold(map.get(h.etfId)!, a.kind).ok).toBe(true);
      }
    }
    const dc = defaultScenario.accounts.find((a) => a.kind === 'dc_irp')!;
    expect(validateAllocation(dc, map, reg).ok).toBe(true);
  });
  it('runs fast', () => {
    let t = performance.now();
    const r = simulate(defaultScenario, ETF_PRESETS);
    expect(performance.now() - t).toBeLessThan(1500);
    expect(r.errors).toEqual([]);
    expect(r.warnings.filter((w) => w.code === 'ISA_LIMIT' || w.code === 'PENSION_LIMIT')).toEqual([]);
    t = performance.now();
    solveMaxWithdrawal(defaultScenario, ETF_PRESETS);
    expect(performance.now() - t).toBeLessThan(5000);
    expect(compareScenarios(defaultScenario, ETF_PRESETS).taxAlphaLifetime).toBeGreaterThan(0);
  });
});
