import type { Scenario } from '../engine';

/** 예시(가정값) 시나리오. UI에서 "예시"로 표시한다. 물가·연봉·적립 증액률·퇴직소득세율은 data/recommendations 추천값(가정). */
export const defaultScenario: Scenario = {
  schemaVersion: 1,
  profile: {
    birthDate: '1991-06-15', currentAge: 35, // 2027-01-01 기준 만 35세
    retirementAge: 60, pensionStartAge: 60, endAge: 95,
    annualSalary: 60_000_000, salaryGrowth: 0.03, inflation: 0.02, contributionGrowth: 0.03,
    otherMonthlyIncomeReal: 1_000_000, startYear: 2027, startMonth: 1,
  },
  accounts: [
    {
      id: 'taxable-kr', kind: 'taxable_kr', label: '일반(국내)', initialBalance: 0, monthlyContribution: 300_000,
      holdings: [{ etfId: 'kodex-200', weight: 1 }],
    },
    {
      id: 'taxable-us', kind: 'taxable_us', label: '해외직투', initialBalance: 0, monthlyContribution: 300_000,
      holdings: [{ etfId: 'voo', weight: 0.7 }, { etfId: 'schd', weight: 0.3 }],
    },
    {
      id: 'isa', kind: 'isa', label: 'ISA(중개형)', isaType: 'general', initialBalance: 0, monthlyContribution: 1_000_000,
      holdings: [{ etfId: 'tiger-us-nasdaq100', weight: 0.6 }, { etfId: 'sol-us-dividend-dowjones', weight: 0.4 }],
      isaCycleYears: 3, isaMaturityAction: 'toPension', isaMaturityTargetId: 'pension-savings',
    },
    {
      id: 'pension-savings', kind: 'pension_savings', label: '연금저축펀드', initialBalance: 0, monthlyContribution: 500_000,
      holdings: [{ etfId: 'tiger-us-sp500', weight: 1 }],
    },
    {
      id: 'dc', kind: 'dc_irp', label: 'DC형 퇴직연금', subtype: 'DC', initialBalance: 20_000_000, monthlyContribution: 250_000,
      employerContributionRate: 1 / 12,
      holdings: [
        { etfId: 'tiger-us-sp500', weight: 0.5 },
        { etfId: 'tiger-us-nasdaq100', weight: 0.2 },
        { etfId: 'ace-us-sp500-ust-mixed50-active', weight: 0.3 },
      ],
    },
  ],
  options: {
    reinvestDistributions: true, reinvestTaxRefund: true, refundTargetAccountId: 'pension-savings',
    harvestUsGainsAnnually: true, lifeAnnuity: false, retirementIncomeTaxRate: 0.04,
    targetMonthlyWithdrawalReal: 3_000_000, showReal: true,
  },
  regulationId: 'current-2026-12',
  customRegulations: [],
  customEtfs: [],
  etfOverrides: {},
};
