import { describe, expect, it } from 'vitest';
import { canHold, type AccountKind } from '../../engine';
import { ETF_PRESETS } from '../presets';
import { INDEX_CHOICES, etfIdForKind, indexChoiceForEtfId } from '../indexChoices';

const byId = new Map(ETF_PRESETS.map((e) => [e.id, e]));
const KR_KINDS: AccountKind[] = ['taxable_kr', 'isa', 'pension_savings', 'dc_irp'];

describe('index choices', () => {
  it('has the research index map in order, grouped 주식 / 채권·안전', () => {
    expect(INDEX_CHOICES.map((c) => c.key)).toEqual([
      'nasdaq100', 'sp500', 'kospi200', 'kosdaq150', 'us-dividend-dowjones',
      'short-rate', 'kr-treasury-3y', 'kr-treasury-10y', 'us-treasury-30y', 'agg-bond', 'bond-mixed50', 'tdf',
    ]);
    expect(new Set(INDEX_CHOICES.map((c) => c.group))).toEqual(new Set(['주식', '채권·안전']));
    expect(INDEX_CHOICES.filter((c) => c.group === '주식').map((c) => c.key)).toEqual([
      'nasdaq100', 'sp500', 'kospi200', 'kosdaq150', 'us-dividend-dowjones',
    ]);
  });

  it('every mapped id exists in the presets', () => {
    for (const c of INDEX_CHOICES) {
      for (const id of [c.krEtfId, c.usEtfId]) if (id !== null) expect(byId.has(id), id).toBe(true);
    }
  });

  it('mapped KR ETF is holdable in each KR account kind its allowedAccounts lists', () => {
    for (const c of INDEX_CHOICES) {
      if (c.krEtfId === null) continue;
      const e = byId.get(c.krEtfId)!;
      expect(e.listing).toBe('KR');
      for (const k of KR_KINDS) {
        if (e.allowedAccounts.includes(k)) expect(canHold(e, k).ok, `${e.id} in ${k}`).toBe(true);
      }
      expect(canHold(e, 'taxable_kr').ok).toBe(true);
    }
  });

  it('mapped US ETF is holdable in taxable_us', () => {
    for (const c of INDEX_CHOICES) {
      if (c.usEtfId === null) continue;
      const e = byId.get(c.usEtfId)!;
      expect(e.listing).toBe('US');
      expect(canHold(e, 'taxable_us').ok, e.id).toBe(true);
    }
  });

  it('etfIdForKind picks the US id for taxable_us and the KR id otherwise', () => {
    const sp = INDEX_CHOICES.find((c) => c.key === 'sp500')!;
    expect(etfIdForKind(sp, 'taxable_us')).toBe('voo');
    for (const k of KR_KINDS) expect(etfIdForKind(sp, k)).toBe('tiger-us-sp500');
    const k200 = INDEX_CHOICES.find((c) => c.key === 'kospi200')!;
    expect(etfIdForKind(k200, 'taxable_us')).toBeNull();
  });

  it('indexChoiceForEtfId finds the choice for a mapped KR or US id, else undefined', () => {
    expect(indexChoiceForEtfId('voo')?.label).toBe('S&P500');
    expect(indexChoiceForEtfId('tiger-us-sp500')?.label).toBe('S&P500');
    expect(indexChoiceForEtfId('kodex-kosdaq150')?.label).toBe('코스닥150');
    expect(indexChoiceForEtfId('soxl')).toBeUndefined();
  });
});
