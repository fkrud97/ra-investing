import { describe, expect, it } from 'vitest';
import {
  applyRefund, contributionLimits, harvestUsGains, recordContribution, settleIsa, transferIn, usYearEndTax,
  yearEndTaxCredit,
} from '../annual';
import { accountValue, initAccountState } from '../state';
import { cd, makeAccount, makeCtx, makeEtf, runMonths, voo } from './fixtures';

const kr = makeEtf({ id: 'kr' });
const ctx = makeCtx([kr, cd, voo]);
const psAcc = makeAccount('pension_savings', [{ etfId: 'kr', weight: 1 }], { initialBalance: 0 });

function ps(amountPerMonth: number) {
  let s = initAccountState(psAcc, ctx.etfs);
  for (let i = 0; i < 12; i++) s = recordContribution(s, amountPerMonth);
  return s;
}

describe('yearEndTaxCredit', () => {
  it('500k x 12, salary 50M -> refund 990,000, nothing to bucket1', () => {
    const r = yearEndTaxCredit([ps(500_000)], [psAcc], 50_000_000);
    expect(r.refund).toBeCloseTo(990_000, 6);
    expect(r.states[0].bucket1).toBeCloseTo(0, 6);
    expect(r.states[0].personalContribThisYear).toBe(0);
  });
  it('600k x 12 -> refund 990,000, bucket1 1.2M', () => {
    const r = yearEndTaxCredit([ps(600_000)], [psAcc], 50_000_000);
    expect(r.refund).toBeCloseTo(990_000, 6);
    expect(r.creditBase).toBeCloseTo(6_000_000, 6);
    expect(r.states[0].bucket1).toBeCloseTo(1_200_000, 6);
  });
  it('splits non-credited amount proportionally and resets all accounts', () => {
    const a2 = { ...psAcc, id: 'ps2' };
    const s1 = ps(600_000);
    const s2 = { ...initAccountState(a2, ctx.etfs), personalContribThisYear: 3_600_000 };
    const isa = { ...initAccountState(makeAccount('isa', []), ctx.etfs), personalContribThisYear: 5 };
    const r = yearEndTaxCredit([s1, s2, isa], [psAcc, a2, makeAccount('isa', [])], 50_000_000);
    // total 10.8M, creditBase 9M (ps capped 6M + irp 0 => 6M)... ps combined = 10.8M -> min(6M) = 6M
    expect(r.creditBase).toBeCloseTo(6_000_000, 6);
    expect(r.states[0].bucket1 + r.states[1].bucket1).toBeCloseTo(4_800_000, 6);
    expect(r.states[0].bucket1).toBeCloseTo(4_800_000 * (7_200_000 / 10_800_000), 6);
    expect(r.states.every((x) => x.personalContribThisYear === 0 && x.isaConversionThisYear === 0)).toBe(true);
  });
});

describe('ISA settlement and conversion', () => {
  const isaAcc = makeAccount('isa', [{ etfId: 'g10', weight: 1 }], { initialBalance: 10_000_000, isaType: 'general' });
  const g10 = makeEtf({ id: 'g10', expectedReturn: 0.1, totalFee: 0, expectedYield: 0, taxableGainRatio: 1 });
  const c10 = makeCtx([g10, kr]);
  it('settles after 36 months', () => {
    const s = runMonths(initAccountState(isaAcc, c10.etfs), 36, c10);
    expect(s.isaTaxableIncome).toBeCloseTo(3_310_000, 0);
    const r = settleIsa(s, isaAcc, { ...c10, monthIndex: 35 });
    expect(r.tax).toBeCloseTo(129_690, 0);
    expect(r.proceeds).toBeCloseTo(13_180_310, 0);
    expect(accountValue(r.s)).toBe(0);
    expect(r.s.isaTaxableIncome).toBe(0);
    expect(r.s.isaStartMonth).toBe(36);
  });
  it('conversion to pension: credit base and bucket1', () => {
    const s = runMonths(initAccountState(isaAcc, c10.etfs), 36, c10);
    const { proceeds } = settleIsa(s, isaAcc, { ...c10, monthIndex: 35 });
    const target = initAccountState(psAcc, c10.etfs);
    const t2 = transferIn(target, [{ etfId: 'kr', weight: 1 }], proceeds, c10, { countsAsIsaConversion: true });
    expect(t2.isaConversionThisYear).toBeCloseTo(proceeds, 6);
    expect(t2.personalContribThisYear).toBe(0);
    expect(accountValue(t2)).toBeCloseTo(proceeds, 6);
    const r = yearEndTaxCredit([t2], [psAcc], 50_000_000);
    expect(r.creditBase).toBeCloseTo(10_318_031, 0);
    expect(r.refund).toBeCloseTo(1_702_475.1, 0);
    expect(r.states[0].bucket1).toBeCloseTo(2_862_279, 0);
  });
  it('settleIsa early (중도해지): 15.4% on taxable income, no allowance', () => {
    const s = runMonths(initAccountState(isaAcc, c10.etfs), 12, c10);
    const r = settleIsa(s, isaAcc, { ...c10, monthIndex: 12 }, { early: true });
    expect(r.tax).toBeCloseTo(s.isaTaxableIncome * 0.154, 6);
    expect(r.proceeds).toBeCloseTo(accountValue(s) - r.tax, 6);
  });
  it('transferIn uncredited: lands in bucket1, not a contribution or conversion', () => {
    const t = transferIn(initAccountState(psAcc, c10.etfs), [{ etfId: 'kr', weight: 1 }], 100, c10, {
      countsAsIsaConversion: false, uncredited: true,
    });
    expect([t.personalContribThisYear, t.isaConversionThisYear, t.bucket1]).toEqual([0, 0, 100]);
  });
  it('uncredited part of a large conversion goes to bucket1 (not dropped)', () => {
    const t = { ...initAccountState(psAcc, c10.etfs), isaConversionThisYear: 30_000_000 };
    const r = yearEndTaxCredit([t], [psAcc], 50_000_000);
    // creditBase = min(30M, 9M + min(3M, 3M)) = 12M -> 18M uncredited
    expect(r.creditBase).toBeCloseTo(12_000_000, 6);
    expect(r.states[0].bucket1).toBeCloseTo(18_000_000, 6);
  });
  it('transferIn without conversion counts as personal contribution', () => {
    const t = transferIn(initAccountState(psAcc, c10.etfs), [{ etfId: 'kr', weight: 1 }], 100, c10, { countsAsIsaConversion: false });
    expect([t.personalContribThisYear, t.isaConversionThisYear]).toEqual([100, 0]);
  });
});

describe('applyRefund', () => {
  it('buys target holdings and records contribution', () => {
    const s = initAccountState(psAcc, ctx.etfs);
    const out = applyRefund([s], psAcc.id, 990_000, ctx, [psAcc]);
    expect(accountValue(out[0])).toBeCloseTo(990_000, 6);
    expect(out[0].personalContribThisYear).toBe(990_000);
  });
  it('unknown or missing target returns states unchanged', () => {
    const s = [initAccountState(psAcc, ctx.etfs)];
    expect(applyRefund(s, undefined, 1, ctx, [psAcc])).toBe(s);
    expect(applyRefund(s, 'nope', 1, ctx, [psAcc])).toBe(s);
  });
});

describe('US gains', () => {
  const usAcc = makeAccount('taxable_us', [{ etfId: 'voo', weight: 1 }], { initialBalance: 10_000_000, initialCostBasis: 6_000_000 });
  it('harvests up to 2.5M, no tax', () => {
    const s = harvestUsGains(initAccountState(usAcc, ctx.etfs));
    expect(s.realizedUsGainThisYear).toBeCloseTo(2_500_000, 6);
    expect(s.holdings[0].costBasis).toBeCloseTo(8_500_000, 6);
    const r = usYearEndTax(s);
    expect(r.tax).toBe(0);
    expect(r.s.realizedUsGainThisYear).toBe(0);
  });
  it('harvest respects already realized, ignores other kinds', () => {
    const s0 = { ...initAccountState(usAcc, ctx.etfs), realizedUsGainThisYear: 2_000_000 };
    expect(harvestUsGains(s0).realizedUsGainThisYear).toBeCloseTo(2_500_000, 6);
    const kS = initAccountState(psAcc, ctx.etfs);
    expect(harvestUsGains(kS)).toBe(kS);
  });
  it('3.5M realized -> tax 220,000, paid from cash then holdings', () => {
    const s0 = { ...initAccountState(usAcc, ctx.etfs), realizedUsGainThisYear: 3_500_000, cash: 100_000 };
    const before = accountValue(s0);
    const r = usYearEndTax(s0);
    expect(r.tax).toBeCloseTo(220_000, 6);
    expect(r.s.cash).toBe(0);
    expect(accountValue(r.s)).toBeCloseTo(before - 220_000, 6);
  });
  it('subtracts tax prepaid during withdrawals and resets both counters', () => {
    const s0 = {
      ...initAccountState(usAcc, ctx.etfs), realizedUsGainThisYear: 3_500_000, usTaxPrepaidThisYear: 100_000, cash: 500_000,
    };
    const r = usYearEndTax(s0);
    expect(r.tax).toBeCloseTo(120_000, 6);
    expect(r.s.cash).toBeCloseTo(380_000, 6);
    expect(r.s.realizedUsGainThisYear).toBe(0);
    expect(r.s.usTaxPrepaidThisYear).toBe(0);
    const over = usYearEndTax({ ...s0, usTaxPrepaidThisYear: 300_000 });
    expect(over.tax).toBe(0);
  });
});

describe('contributionLimits', () => {
  it('clamps pension 2M x 12 to 18M with warning', () => {
    let s = initAccountState(psAcc, ctx.etfs);
    let total = 0;
    const codes: string[] = [];
    for (let m = 0; m < 12; m++) {
      const r = contributionLimits([s], [psAcc], { [psAcc.id]: 2_000_000 }, 2027);
      total += r.allowed[psAcc.id];
      s = recordContribution(s, r.allowed[psAcc.id]);
      codes.push(...r.warnings.map((w) => w.code));
    }
    expect(total).toBe(18_000_000);
    expect(new Set(codes)).toEqual(new Set(['PENSION_LIMIT']));
  });
  it('pension limit is combined across accounts; ISA separate', () => {
    const irp = makeAccount('dc_irp', [], { id: 'irp', subtype: 'IRP' });
    const isa = makeAccount('isa', [], { id: 'isa' });
    const accs = [psAcc, irp, isa];
    const sts = accs.map((a) => initAccountState(a, ctx.etfs));
    sts[0] = { ...sts[0], personalContribThisYear: 17_000_000 };
    sts[2] = { ...sts[2], personalContribThisYear: 19_500_000 };
    const r = contributionLimits(sts, accs, { [psAcc.id]: 500_000, irp: 2_000_000, isa: 1_000_000 }, 2027);
    expect(r.allowed[psAcc.id]).toBe(500_000);
    expect(r.allowed.irp).toBe(500_000);
    expect(r.allowed.isa).toBe(500_000);
    expect(r.warnings.map((w) => w.code).sort()).toEqual(['ISA_LIMIT', 'PENSION_LIMIT']);
  });
});
