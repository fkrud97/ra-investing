import { describe, expect, it } from 'vitest';
import {
  annualTaxCredit, bucket3Tax, distributionTax, distributionTaxRate, isaEarlyTerminationTax, isaSettlementTax, pensionAgeRate,
  pensionPayoutLimit, retirementIncomeReduction, taxCreditRate, usCapitalGainsTax,
} from '../tax';
import { makeEtf as etf } from './fixtures';

describe('tax', () => {
  it('distribution tax', () => {
    expect(distributionTaxRate('taxable_kr')).toBe(0.154);
    expect(distributionTaxRate('taxable_us')).toBe(0.15);
    expect(distributionTaxRate('dc_irp')).toBe(0);
    expect(distributionTax(100_000, etf({ taxFreeRatio: 0.5 }), 'taxable_kr')).toBeCloseTo(7_700);
    expect(distributionTax(100_000, etf(), 'isa')).toBe(0);
  });
  it('pension age rate', () => {
    expect(pensionAgeRate(69, false)).toBe(0.055); expect(pensionAgeRate(70, false)).toBe(0.044);
    expect(pensionAgeRate(80, false)).toBe(0.033); expect(pensionAgeRate(60, true)).toBe(0.033);
    expect(pensionAgeRate(85, true)).toBe(0.033);
  });
  it('retirement income reduction', () => {
    expect(retirementIncomeReduction(10)).toBe(0.7); expect(retirementIncomeReduction(11)).toBe(0.6);
    expect(retirementIncomeReduction(20)).toBe(0.6); expect(retirementIncomeReduction(21)).toBe(0.5);
  });
  it('pension payout limit', () => {
    expect(pensionPayoutLimit(100_000_000, 1)).toBeCloseTo(12_000_000);
    expect(pensionPayoutLimit(100_000_000, 11)).toBe(Infinity);
  });
  it('bucket3 tax', () => {
    expect(bucket3Tax(15_000_000, 65, false)).toBeCloseTo(825_000);
    expect(bucket3Tax(15_000_001, 65, false)).toBeCloseTo(2_475_000.165);
  });
  it('isa settlement tax', () => {
    expect(isaSettlementTax(5_000_000, 'general')).toBeCloseTo(297_000);
    expect(isaSettlementTax(3_000_000, 'seomin')).toBe(0);
  });
  it('us capital gains tax', () => {
    expect(usCapitalGainsTax(3_500_000)).toBeCloseTo(220_000);
    expect(usCapitalGainsTax(1_000_000)).toBe(0);
  });
  it('tax credit', () => {
    expect(taxCreditRate(55_000_000)).toBe(0.165); expect(taxCreditRate(55_000_001)).toBe(0.132);
    expect(annualTaxCredit({ pensionSavingsPersonal: 6e6, irpPersonal: 3e6, isaConversion: 0, annualSalary: 50e6 }).credit).toBeCloseTo(1_485_000);
    expect(annualTaxCredit({ pensionSavingsPersonal: 6e6, irpPersonal: 3e6, isaConversion: 0, annualSalary: 55_000_001 }).credit).toBeCloseTo(1_188_000);
    expect(annualTaxCredit({ pensionSavingsPersonal: 8e6, irpPersonal: 0, isaConversion: 0, annualSalary: 50e6 }).creditBase).toBe(6e6);
    expect(annualTaxCredit({ pensionSavingsPersonal: 6e6, irpPersonal: 3e6, isaConversion: 30e6, annualSalary: 50e6 }).credit).toBeCloseTo(1_980_000);
  });
});

describe('isaEarlyTerminationTax (R13: 중도해지)', () => {
  it('15.4% of positive taxable income, no allowance', () => {
    expect(isaEarlyTerminationTax(1_000_000)).toBeCloseTo(154_000, 6);
    expect(isaEarlyTerminationTax(-500_000)).toBe(0);
  });
});
