import { describe, expect, it } from 'vitest';
import { TAX } from '../taxRules';
import { getRegulation, REGULATION_PRESETS } from '../regulation';

describe('TAX constants', () => {
  it('has the headline values', () => {
    expect(TAX.krWithholding.value).toBe(0.154);
    expect(TAX.pensionSeparateThreshold.value).toBe(15_000_000);
    expect(TAX.usDistributionWithholding.value).toBe(0.15);
    expect(TAX.usCapGainsDeduction.value).toBe(2_500_000);
    expect(TAX.usCapGainsRate.value).toBe(0.22);
    expect(TAX.isaTaxFreeGeneral.value).toBe(2_000_000);
    expect(TAX.isaTaxFreeSeomin.value).toBe(4_000_000);
    expect(TAX.isaExcessRate.value).toBe(0.099);
    expect(TAX.isaAnnualLimit.value).toBe(20_000_000);
    expect(TAX.pensionSavingsCreditLimit.value).toBe(6_000_000);
    expect(TAX.pensionCombinedCreditLimit.value).toBe(9_000_000);
    expect(TAX.pensionAnnualContributionLimit.value).toBe(18_000_000);
    expect(TAX.isaTransferExtraCreditRate.value).toBe(0.1);
    expect(TAX.isaTransferExtraCreditMax.value).toBe(3_000_000);
    expect(TAX.creditRateLowIncome.value).toBe(0.165);
    expect(TAX.creditRateHighIncome.value).toBe(0.132);
    expect(TAX.creditIncomeThreshold.value).toBe(55_000_000);
    expect(TAX.pensionTaxUnder70.value).toBe(0.055);
    expect(TAX.pensionTaxUnder80.value).toBe(0.044);
    expect(TAX.pensionTax80Plus.value).toBe(0.033);
    expect(TAX.pensionTaxLifeAnnuity.value).toBe(0.033);
    expect(TAX.pensionSeparateRate.value).toBe(0.165);
    expect(TAX.retirementIncomeReductionYears1to10.value).toBe(0.7);
    expect(TAX.retirementIncomeReductionYears11to20.value).toBe(0.6);
    expect(TAX.retirementIncomeReductionYears21Plus.value).toBe(0.5);
    expect(TAX.otherIncomeRate.value).toBe(0.165);
    expect(TAX.financialIncomeThreshold.value).toBe(20_000_000);
  });

  it('final-review constants (R13 + regulatory literals moved out of the engine)', () => {
    expect(TAX.isaMinHoldingMonths.value).toBe(36);
    expect(TAX.isaMinHoldingMonths.verified).toBe(true);
    expect(TAX.minPensionStartAge.value).toBe(55);
    expect(TAX.pensionPayoutLimitRate.value).toBe(1.2);
    expect(TAX.pensionPayoutLimitYears.value).toBe(11);
    expect(TAX.pensionTaxAgeBracket1.value).toBe(70);
    expect(TAX.pensionTaxAgeBracket2.value).toBe(80);
    expect(TAX.retirementIncomeReductionBracket1.value).toBe(10);
    expect(TAX.retirementIncomeReductionBracket2.value).toBe(20);
  });

  it('every constant carries asOf, source, verified', () => {
    for (const c of Object.values(TAX)) {
      expect(c.asOf).toBe('2026-12-13');
      expect(c.source.length).toBeGreaterThan(0);
      expect(typeof c.verified).toBe('boolean');
    }
  });

  it('ISA limits are verified', () => {
    expect(TAX.isaAnnualLimit.verified).toBe(true);
    expect(TAX.isaTaxFreeGeneral.verified).toBe(true);
    expect(TAX.isaTaxFreeSeomin.verified).toBe(true);
  });
});

describe('regulation', () => {
  it('falls back to the current preset', () => {
    expect(getRegulation('nope', []).id).toBe('current-2026-12');
  });
  it('finds the relaxed preset', () => {
    const r = getRegulation('irp-relaxed-hypothetical', []);
    expect(r.riskCap).toBe(1.0);
    expect(r.confirmed).toBe(false);
  });
  it('current preset defaults', () => {
    const r = getRegulation('current-2026-12', []);
    expect(r).toMatchObject({ riskCap: 0.7, safeMixEquityCap: 0.5, tdfAsSafe: true, overLimitPolicy: 'blockNewBuys', asOf: '2026-12-13', confirmed: true });
    expect(REGULATION_PRESETS).toHaveLength(2);
  });
  it('custom regulations take part in lookup', () => {
    const custom = { ...REGULATION_PRESETS[0], id: 'mine', riskCap: 0.5 };
    expect(getRegulation('mine', [custom]).riskCap).toBe(0.5);
  });
});
