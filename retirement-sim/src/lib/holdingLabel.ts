import { etfIdForKind, indexChoiceForEtfId, type IndexChoice } from '../data/indexChoices';
import type { AccountKind, Etf } from '../engine';

/** 이 계좌 종류에서 etfId가 대표 지수 매핑 id면 그 지수 선택지. */
export function mappedChoice(etfId: string, kind: AccountKind): IndexChoice | undefined {
  const c = indexChoiceForEtfId(etfId);
  return c && etfIdForKind(c, kind) === etfId ? c : undefined;
}

/** 보유 종목 표시 이름: 매핑된 대표 ETF면 지수 이름, 아니면 ETF 이름(없으면 id). */
export function holdingLabel(etfId: string, kind: AccountKind, etfs: Map<string, Etf>): string {
  return mappedChoice(etfId, kind)?.label ?? etfs.get(etfId)?.name ?? etfId;
}
