/**
 * 추천 기본값과 근거. 값·근거·출처는 docs/superpowers/research/v2-defaults-and-etfs.json 만 사용한다(기준일 2026-12-14).
 * 추천값은 입력을 대신 채우지 않는다: UI가 "추천"으로 보여 주고 사용자가 [적용]할 때만 반영한다.
 */
export interface Recommendation {
  label: string;
  value: number;
  /** 한 줄 근거 */
  basis: string;
  /** 펼쳐 보는 상세 근거 */
  detail: string;
  sources: string[];
  asOf: string;
  verified: boolean;
  /** 공식 근거가 아닌 가정값 */
  isAssumption: boolean;
  /** 보수적 대안(종료 나이 95 등) */
  conservativeValue?: number;
}

const AS_OF = '2026-12-14';

export type RecommendationKey =
  | 'retirementAge' | 'pensionStartAge' | 'endAge'
  | 'inflation' | 'salaryGrowth' | 'contributionGrowth' | 'retirementIncomeTaxRate';

export const PRIVATE_PENSION_MIN_AGE = 55;

export const RECOMMENDATIONS: Record<RecommendationKey, Recommendation> = {
  retirementAge: {
    label: '은퇴 나이', value: 60,
    basis: '현행 법정 정년 60세 이상(고령자고용법 제19조).',
    detail: '정년 65세(2029년부터 2년마다 1세, 2037년 65세) 단계적 연장 개정안(의안번호 2223544)이 2026-12-03 발의됐으나 국회 계류 중이며 미통과. 65세는 선택 시나리오로 직접 입력하세요. 입법 현황은 뉴스 요약 기준.',
    sources: [
      'https://newsis.com/view/NISX20261205_0003897088',
      'https://mt.co.kr/politics/2026/11/30/2026112918203499168',
      'https://www.segye.com/newsView/20260204502593',
    ],
    asOf: AS_OF, verified: true, isAssumption: false,
  },
  pensionStartAge: {
    label: '연금 개시 나이', value: PRIVATE_PENSION_MIN_AGE,
    basis: '연금저축·IRP는 만 55세 이후 연금 수령 가능 — 은퇴 나이와 55세 중 큰 값.',
    detail: '연금계좌에서 연금으로 받으려면 만 55세 이후 개시 신청, 가입 후 5년 경과(퇴직금 이체분은 예외)가 필요합니다. 국세청 원문 미열람, 찾기쉬운생활법령 기준.',
    sources: [
      'https://www.easylaw.go.kr/CSA/template/hwp/csm/2056/3-1-1-2/parsed/content.view.html',
      'https://investpension.miraeasset.com/contents/view.do?idx=22646',
    ],
    asOf: AS_OF, verified: true, isAssumption: false,
  },
  endAge: {
    label: '종료 나이', value: 90, conservativeValue: 95,
    basis: '60세 기대여명(남 83.7세·여 88.4세까지)은 평균이라 여유를 둔 가정 — 보수적으로는 95세.',
    detail: '국가데이터처 2024년 생명표(2025-12-03 발표): 출생 기대수명 83.7세(남 80.8, 여 86.6), 60세 기대여명 남 23.7년·여 28.4년. 평균이므로 절반은 더 오래 삽니다. 90·95세 권장은 가정입니다.',
    sources: [
      'https://www.newsis.com/view/NISX20251203_0003426271',
      'https://www.heraldk.com/article/2025120220435350420',
      'https://www.index.go.kr/unify/idx-info.do?idxCd=2758',
    ],
    asOf: AS_OF, verified: true, isAssumption: true,
  },
  inflation: {
    label: '물가상승률', value: 0.02,
    basis: '한국은행 물가안정목표 2%를 장기 가정으로 사용.',
    detail: '2026년 실적은 유가 영향으로 6월 3.2%, 7월 2.8% 등 목표를 웃돌았습니다(뉴스 요약). 한국은행 공식 문서는 확인 못해 미확인 표시.',
    sources: [
      'https://www.ddaily.co.kr/page/view/2026030610450847888',
      'https://news.mtn.co.kr/news-detail/2026070910163697900',
    ],
    asOf: AS_OF, verified: false, isAssumption: true,
  },
  salaryGrowth: {
    label: '연봉 상승률', value: 0.03,
    basis: '최근 임금총액 증가 약 2.9~3.5%(비공식) 기준 보수적 가정 3%.',
    detail: '2025 상반기 상용근로자 월평균 임금총액 418.8만 원, 전년 동기 +3.5%(한경 보도, 특별급여 영향). 경총 분석 2025 연 임금총액 +2.9%(비공식). 고용노동부 공식 연간 증가율은 확인 못함.',
    sources: [
      'https://www.hankyung.com/article/202509217147P',
      'https://www.index.go.kr/unity/potal/indicator/IndexInfo.do?idxCd=8085',
    ],
    asOf: AS_OF, verified: false, isAssumption: true,
  },
  contributionGrowth: {
    label: '적립 증액률', value: 0.02,
    basis: '공식 근거 없음 — 물가상승률(2%)에 맞춰 실질 적립액을 유지하는 가정.',
    detail: '적립액을 물가만큼 늘려 실질 금액을 유지한다고 가정합니다. 연봉 상승률(3%)에 맞추면 기본 계좌 구성에서 ISA(2045년)·연금(2048년) 연 납입 한도에 닿아 초과분이 적립되지 않습니다.',
    sources: [],
    asOf: AS_OF, verified: false, isAssumption: true,
  },
  retirementIncomeTaxRate: {
    label: '퇴직소득세 실효세율', value: 0.04,
    basis: '계산기 예시(퇴직급여 1억·근속 10년 약 3.8~4.3%) 기준 가정 4%.',
    detail: '5천만 원·10년은 약 1.5%(지방소득세 포함). 근속이 길수록 낮아집니다. 국세청 공식 예시는 못 찾았으니 근속연수공제·환산급여 공식으로 직접 계산해 넣기를 권합니다.',
    sources: [
      'https://investpension.miraeasset.com/contents/view.do?idx=13929',
      'https://glasswallet.com/calculate/retirement-tax/calculation-method/',
      'https://brunch.co.kr/@bexy00/437',
    ],
    asOf: AS_OF, verified: false, isAssumption: true,
  },
};

export const RATE_RECOMMENDATIONS = ['inflation', 'salaryGrowth', 'contributionGrowth', 'retirementIncomeTaxRate'] as const;
export type RateRecommendationKey = (typeof RATE_RECOMMENDATIONS)[number];

/** 추천 연금 개시 나이 = max(55, 은퇴 나이) */
export function recommendedPensionStartAge(retirementAge: number): number {
  return Math.max(PRIVATE_PENSION_MIN_AGE, retirementAge);
}

/** 국민연금 노령연금 지급개시연령(가입기간 10년 이상). 참고 정보. */
export const NPS_START_AGE_TABLE: { from: number; to: number | null; age: number; label: string }[] = [
  { from: 1953, to: 1956, age: 61, label: '1953~56년생' },
  { from: 1957, to: 1960, age: 62, label: '1957~60년생' },
  { from: 1961, to: 1964, age: 63, label: '1961~64년생' },
  { from: 1965, to: 1968, age: 64, label: '1965~68년생' },
  { from: 1969, to: null, age: 65, label: '1969년생 이후' },
];

export const NPS_SOURCES = [
  'https://www.nps.or.kr/pnsinfo/ntpsklg/getOHAF0056M0.do?menuId=MN24001118%29',
  'https://www.easylaw.go.kr/CSA/template/hwp/csm/2056/2-1-1-2/parsed/content.view.html',
];

export function npsStartAge(birthYear: number): number | null {
  const row = NPS_START_AGE_TABLE.find((r) => birthYear >= r.from && (r.to === null || birthYear <= r.to));
  return row ? row.age : null;
}
