import { TAX } from '../config/taxRules';
import type { AccountKind, Etf } from './types';

export function distributionTaxRate(kind: AccountKind): number {
  if (kind === 'taxable_kr') return TAX.krWithholding.value;
  if (kind === 'taxable_us') return TAX.usDistributionWithholding.value;
  return 0;
}

export function distributionTax(gross: number, etf: Etf, kind: AccountKind): number {
  return gross * (1 - etf.taxFreeRatio) * distributionTaxRate(kind);
}

export function pensionAgeRate(age: number, lifeAnnuity: boolean): number {
  const ageRate = age < TAX.pensionTaxAgeBracket1.value ? TAX.pensionTaxUnder70.value
    : age < TAX.pensionTaxAgeBracket2.value ? TAX.pensionTaxUnder80.value
    : TAX.pensionTax80Plus.value;
  return lifeAnnuity ? Math.min(ageRate, TAX.pensionTaxLifeAnnuity.value) : ageRate;
}

export function retirementIncomeReduction(yearIndex: number): number {
  if (yearIndex <= TAX.retirementIncomeReductionBracket1.value) return TAX.retirementIncomeReductionYears1to10.value;
  if (yearIndex <= TAX.retirementIncomeReductionBracket2.value) return TAX.retirementIncomeReductionYears11to20.value;
  return TAX.retirementIncomeReductionYears21Plus.value;
}

export function pensionPayoutLimit(balanceStartOfYear: number, yearIndex: number): number {
  const years = TAX.pensionPayoutLimitYears.value;
  if (yearIndex >= years) return Infinity;
  return (balanceStartOfYear / (years - yearIndex)) * TAX.pensionPayoutLimitRate.value;
}

export function bucket3Tax(totalB3: number, age: number, lifeAnnuity: boolean): number {
  if (totalB3 <= TAX.pensionSeparateThreshold.value) return totalB3 * pensionAgeRate(age, lifeAnnuity);
  return totalB3 * TAX.pensionSeparateRate.value;
}

export function isaSettlementTax(taxableIncome: number, isaType: 'general' | 'seomin'): number {
  const exempt = isaType === 'seomin' ? TAX.isaTaxFreeSeomin.value : TAX.isaTaxFreeGeneral.value;
  return Math.max(0, taxableIncome - exempt) * TAX.isaExcessRate.value;
}

/** ISA 중도해지 (의무가입기간 3년 미충족): 비과세·9.9% 분리과세 없이 과세소득 전액에 일반 원천징수 15.4%. */
export function isaEarlyTerminationTax(taxableIncome: number): number {
  return Math.max(0, taxableIncome) * TAX.krWithholding.value;
}

export function usCapitalGainsTax(realizedGain: number): number {
  return Math.max(0, realizedGain - TAX.usCapGainsDeduction.value) * TAX.usCapGainsRate.value;
}

export function taxCreditRate(annualSalary: number): number {
  return annualSalary <= TAX.creditIncomeThreshold.value ? TAX.creditRateLowIncome.value : TAX.creditRateHighIncome.value;
}

export function annualTaxCredit(i: {
  pensionSavingsPersonal: number; irpPersonal: number; isaConversion: number; annualSalary: number;
}): { creditBase: number; credit: number } {
  const regular = Math.min(
    Math.min(i.pensionSavingsPersonal, TAX.pensionSavingsCreditLimit.value) + i.irpPersonal,
    TAX.pensionCombinedCreditLimit.value,
  );
  const limit = TAX.pensionCombinedCreditLimit.value
    + Math.min(TAX.isaTransferExtraCreditRate.value * i.isaConversion, TAX.isaTransferExtraCreditMax.value);
  const creditBase = Math.min(regular + i.isaConversion, limit);
  return { creditBase, credit: creditBase * taxCreditRate(i.annualSalary) };
}
