import type { AccountKind } from '../engine';

export type IndexGroup = '주식' | '채권·안전';

/** 대표 지수/유형 → 계좌 종류별 대표 ETF. 출처: docs/superpowers/research/v2-defaults-and-etfs.json indexMap. */
export interface IndexChoice {
  key: string;
  label: string;
  group: IndexGroup;
  /** 국내 상장 대표 ETF (일반(국내)·ISA·연금저축·DC/IRP) */
  krEtfId: string | null;
  /** 미국 상장 대표 ETF (해외직투) */
  usEtfId: string | null;
}

export const INDEX_GROUPS: IndexGroup[] = ['주식', '채권·안전'];

export const INDEX_CHOICES: IndexChoice[] = [
  { key: 'nasdaq100', label: '나스닥100', group: '주식', krEtfId: 'tiger-us-nasdaq100', usEtfId: 'qqq' },
  { key: 'sp500', label: 'S&P500', group: '주식', krEtfId: 'tiger-us-sp500', usEtfId: 'voo' },
  { key: 'kospi200', label: '코스피200', group: '주식', krEtfId: 'kodex-200', usEtfId: null },
  { key: 'kosdaq150', label: '코스닥150', group: '주식', krEtfId: 'kodex-kosdaq150', usEtfId: null },
  { key: 'us-dividend-dowjones', label: '미국배당다우존스', group: '주식', krEtfId: 'tiger-us-dividend-dowjones', usEtfId: 'schd' },
  { key: 'short-rate', label: '단기금리(KOFR/CD)', group: '채권·안전', krEtfId: 'kodex-kofr-rate-active', usEtfId: 'sgov' },
  { key: 'kr-treasury-3y', label: '국고채3년', group: '채권·안전', krEtfId: 'kodex-treasury-3y', usEtfId: null },
  { key: 'kr-treasury-10y', label: '국고채10년', group: '채권·안전', krEtfId: 'kodex-treasury-10y-active', usEtfId: null },
  { key: 'us-treasury-30y', label: '미국채 장기(30년)', group: '채권·안전', krEtfId: 'ace-us-30y-ust-active-h', usEtfId: 'tlt' },
  { key: 'agg-bond', label: '종합채권(AA-이상)', group: '채권·안전', krEtfId: 'kodex-aggregate-bond-aa-active', usEtfId: 'bnd' },
  { key: 'bond-mixed50', label: '채권혼합50', group: '채권·안전', krEtfId: 'kodex-200-ust-mixed50', usEtfId: null },
  { key: 'tdf', label: 'TDF(2050)', group: '채권·안전', krEtfId: 'kodex-tdf2050-active', usEtfId: null },
];

/** 해외직투 계좌는 미국 상장 ETF, 그 외 계좌는 국내 상장 ETF. 매핑이 없으면 null. */
export function etfIdForKind(choice: IndexChoice, kind: AccountKind): string | null {
  return kind === 'taxable_us' ? choice.usEtfId : choice.krEtfId;
}

/** 대표 ETF id(국내·미국 어느 쪽이든)로 지수 선택지를 찾는다. */
export function indexChoiceForEtfId(etfId: string): IndexChoice | undefined {
  return INDEX_CHOICES.find((c) => c.krEtfId === etfId || c.usEtfId === etfId);
}
