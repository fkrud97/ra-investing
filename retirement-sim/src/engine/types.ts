export type AccountKind = 'taxable_kr'|'taxable_us'|'isa'|'pension_savings'|'dc_irp';
export type PensionClass = 'risky'|'safe'|'excluded';
export type DistributionFreq = 'none'|'monthly'|'quarterly'|'semiannual'|'annual';
export type EtfCategory = '국내주식'|'국내상장해외주식'|'커버드콜'|'채권혼합'|'채권'|'금리형'|'TDF'|'해외직투';
export interface Etf { id:string; name:string; ticker:string; listing:'KR'|'US'; category:EtfCategory;
  pensionClass:PensionClass; equityRatio:number; taxableGainRatio:number; allowedAccounts:AccountKind[];
  isTR:boolean; distributionFreq:DistributionFreq; taxFreeRatio:number; expectedReturn:number;
  expectedYield:number; totalFee:number; isLeveraged:boolean; derivativeRiskOver40:boolean; isTDF:boolean;
  asOf:string; verified:boolean; sources:string[]; notes?:string;
  distributionMonths?:number[];
  distributionSchedule?:{ recordDayRule:string; payDayRule:string; asOf:string; verified:boolean; sources:string[] } }
export interface HoldingTarget { etfId:string; weight:number }
export interface Account { id:string; kind:AccountKind; label:string; subtype?:'DC'|'IRP'; isaType?:'general'|'seomin';
  initialBalance:number; initialCostBasis?:number; monthlyContribution:number; holdings:HoldingTarget[];
  employerContributionRate?:number;            // DC: 연봉 대비, 기본 1/12
  isaCycleYears?:number; isaMaturityAction?:'toPension'|'toTaxable'; isaMaturityTargetId?:string;
  isaElapsedMonths?:number; initialIsaTaxableIncome?:number;
  initialBucket1?:number; initialBucket2?:number; pensionYearOffset?:number }
/** birthDate: 선택(YYYY-MM-DD). 있으면 UI가 currentAge를 만 나이로 맞춘다. 엔진은 currentAge만 쓴다. */
export interface Profile { birthDate?:string; currentAge:number; retirementAge:number; pensionStartAge:number; endAge:number;
  annualSalary:number; salaryGrowth:number; inflation:number; contributionGrowth:number;
  otherMonthlyIncomeReal:number; startYear:number; startMonth:number }
export interface Options { reinvestDistributions:boolean; reinvestTaxRefund:boolean; refundTargetAccountId?:string;
  harvestUsGainsAnnually:boolean; lifeAnnuity:boolean; retirementIncomeTaxRate:number;
  targetMonthlyWithdrawalReal:number; showReal:boolean }
export interface RegulationConfig { id:string; label:string; riskCap:number; safeMixEquityCap:number;
  tdfAsSafe:boolean; overLimitPolicy:'blockNewBuys'|'forceRebalance'; asOf:string; confirmed:boolean; note:string }
export interface Scenario { schemaVersion:1; profile:Profile; accounts:Account[]; options:Options;
  regulationId:string; customRegulations:RegulationConfig[]; customEtfs:Etf[]; etfOverrides:Record<string, Partial<Etf>> }
export interface Warning { code:string; message:string; accountId?:string; year?:number }
export type WithdrawalTier = 'cash'|'bucket1'|'bucket2'|'bucket3'|'bucket3Excess'|'overLimit'|'taxable_kr'|'taxable_us';
export interface WithdrawalSource { accountId:string; tier:WithdrawalTier; gross:number; tax:number }
export interface WithdrawalRow { year:number; age:number; needNet:number; sources:WithdrawalSource[]; shortfall:number }
export interface YearSummary { year:number; age:number; contributions:number; employerContributions:number;
  distributionsGross:number; taxesPaid:number; taxCreditRefund:number; withdrawalsNet:number;
  endValue:number; priceIndex:number; afterTaxValue:number; afterTaxValueReal:number; byAccount:Record<string,number> }
export interface SimulationResult { years:YearSummary[]; withdrawals:WithdrawalRow[];
  atRetirement:{ value:number; afterTax:number; afterTaxReal:number; cumulativeTax:number; liquidationTax:number; cumulativeRefund:number };
  lifetime:{ totalTax:number; totalRefund:number; endAfterTax:number; endLiquidationTax:number };
  depletionAge:number|null; warnings:Warning[]; errors:Warning[] }
