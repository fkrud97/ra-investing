export interface TaxConstant {
  value: number;
  asOf: string;
  source: string;
  verified: boolean;
}

const AS_OF = '2026-12-13';
const c = (value: number, source: string, verified = true): TaxConstant => ({ value, asOf: AS_OF, source, verified });

const SRC = {
  kbam: 'https://kbam.co.kr/insights/guide/domestic-vs-overseas-etf-tax-comparison (국내/해외 ETF 과세 비교, KB자산운용)',
  isa: 'https://issuebrief.net/isa-account-guide/ (ISA 계좌 안내; 4,000만/500만 확대안은 국회 무산, 금융위 원문 미확인)',
  pensionLaw: '소득세법 제59조의3 (연금계좌 세액공제), 조세특례제한법 제86조의4',
  pensionTax: '소득세법 제129조 (연금소득 원천징수세율), 국세청 연금소득세 안내',
  amend2025: 'https://intn.co.kr/news/articleView.html?idxno=2047657 (2025 개정세법: 종신형 3%, 퇴직소득 20년 초과 50%)',
  isaTransfer: '조세특례제한법 제91조의18 (ISA 만기자금 연금계좌 전환 시 추가 세액공제)',
  sepIncome: '소득세법 제14조·제129조 (사적연금 연 1,500만 초과 시 16.5% 분리과세 선택)',
  fin: '소득세법 제14조 (금융소득종합과세 기준 2,000만 원)',
  isaHolding: '조세특례제한법 제91조의18 (ISA 의무가입기간 3년; 미충족 해지 시 비과세·분리과세 특례 없이 일반과세 15.4%)',
  pensionReceipt: '소득세법 시행령 제40조의2 (연금수령 요건: 55세 이후, 연금수령한도 = 평가액 / (11 − 연금수령연차) × 120%)',
};

export const TAX = {
  krWithholding: c(0.154, SRC.kbam),
  usDistributionWithholding: c(0.15, SRC.kbam + ' / 해외직투 분배금 원천징수'),
  usCapGainsDeduction: c(2_500_000, SRC.kbam + ' / 해외주식 양도소득 기본공제'),
  usCapGainsRate: c(0.22, SRC.kbam + ' / 양도소득세 20% + 지방소득세 2%'),
  isaTaxFreeGeneral: c(2_000_000, SRC.isa),
  isaTaxFreeSeomin: c(4_000_000, SRC.isa),
  isaExcessRate: c(0.099, SRC.isa + ' / 조세특례제한법 제91조의18 (9.9% 분리과세)'),
  isaAnnualLimit: c(20_000_000, SRC.isa),
  pensionSavingsCreditLimit: c(6_000_000, SRC.pensionLaw),
  pensionCombinedCreditLimit: c(9_000_000, SRC.pensionLaw),
  pensionAnnualContributionLimit: c(18_000_000, SRC.pensionLaw),
  isaTransferExtraCreditRate: c(0.1, SRC.isaTransfer),
  isaTransferExtraCreditMax: c(3_000_000, SRC.isaTransfer),
  creditRateLowIncome: c(0.165, SRC.pensionLaw + ' / 총급여 5,500만 원 이하'),
  creditRateHighIncome: c(0.132, SRC.pensionLaw + ' / 총급여 5,500만 원 초과'),
  creditIncomeThreshold: c(55_000_000, SRC.pensionLaw + ' / 총급여 기준'),
  pensionTaxAgeBracket1: c(70, SRC.pensionTax + ' / 연금소득세율 구간 경계 나이 70세'),
  pensionTaxAgeBracket2: c(80, SRC.pensionTax + ' / 연금소득세율 구간 경계 나이 80세'),
  pensionTaxUnder70: c(0.055, SRC.pensionTax + ' / 55~69세'),
  pensionTaxUnder80: c(0.044, SRC.pensionTax + ' / 70~79세'),
  pensionTax80Plus: c(0.033, SRC.pensionTax + ' / 80세 이상'),
  pensionTaxLifeAnnuity: c(0.033, SRC.amend2025 + ' / 2026.1.1 이후 수령분 종신형 3% (+지방세 포함 3.3%)'),
  pensionSeparateThreshold: c(15_000_000, SRC.sepIncome),
  pensionSeparateRate: c(0.165, SRC.sepIncome),
  retirementIncomeReductionBracket1: c(10, SRC.amend2025 + ' / 감면 구간 경계 수령연차 10년'),
  retirementIncomeReductionBracket2: c(20, SRC.amend2025 + ' / 감면 구간 경계 수령연차 20년'),
  retirementIncomeReductionYears1to10: c(0.7, SRC.amend2025 + ' / 연금수령 1~10년차 퇴직소득세의 70%'),
  retirementIncomeReductionYears11to20: c(0.6, SRC.amend2025 + ' / 11~20년차 60%'),
  retirementIncomeReductionYears21Plus: c(0.5, SRC.amend2025 + ' / 21년차~ 50% (2026 시행)'),
  otherIncomeRate: c(0.165, '소득세법 제21조·제129조 (연금계좌 연금외수령 기타소득 16.5%)'),
  financialIncomeThreshold: c(20_000_000, SRC.fin, false),
  isaMinHoldingMonths: c(36, SRC.isaHolding),
  minPensionStartAge: c(55, SRC.pensionReceipt),
  pensionPayoutLimitRate: c(1.2, SRC.pensionReceipt + ' / 한도 배율 120%'),
  pensionPayoutLimitYears: c(11, SRC.pensionReceipt + ' / 11년차부터 한도 없음'),
} as const satisfies Record<string, TaxConstant>;
