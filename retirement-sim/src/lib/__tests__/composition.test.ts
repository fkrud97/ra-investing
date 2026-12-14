import { describe, expect, it } from 'vitest';
import { ETF_PRESETS } from '../../data/presets';
import { defaultScenario } from '../../data/defaultScenario';
import type { Account } from '../../engine';
import { OTHER_COLOR, OTHER_LABEL, buildComposition } from '../composition';

const etfs = new Map(ETF_PRESETS.map((e) => [e.id, e]));
const acc = (id: string, holdings: [string, number][], initialBalance = 0, monthlyContribution = 0, kind: Account['kind'] = 'taxable_kr'): Account =>
  ({ id, kind, label: id, initialBalance, monthlyContribution, holdings: holdings.map(([etfId, weight]) => ({ etfId, weight })) });

describe('buildComposition', () => {
  it('labels holdings by index when mapped, else by ETF name; colours follow first appearance', () => {
    const c = buildComposition(defaultScenario.accounts, etfs);
    const labels = c.order;
    expect(labels).toEqual(['코스피200', 'S&P500', '미국배당다우존스', '나스닥100', 'SOL 미국배당다우존스', 'ACE 미국S&P500미국채혼합50액티브']);
    expect(c.colorOf('코스피200')).toBe('var(--series-1)');
    expect(c.colorOf('S&P500')).toBe('var(--series-2)');
    const us = c.accounts.find((a) => a.id === 'taxable-us')!;
    expect(us.slices.map((s) => [s.label, s.share])).toEqual([['S&P500', 0.7], ['미국배당다우존스', 0.3]]);
    expect(us.slices[0].color).toBe('var(--series-2)'); // same entity, same colour in every donut
  });

  it('overall weights each account by initial balance + 12 months of contribution (1년 후 기준) × weight', () => {
    const { overall } = buildComposition(defaultScenario.accounts, etfs);
    expect(overall.basis).toBe('firstYear');
    // 일반(국내) 0 + 30만×12 = 360만, 전부 코스피200
    expect(overall.slices.find((s) => s.label === '코스피200')!.value).toBe(3_600_000);
    const total = overall.slices.reduce((t, x) => t + x.value, 0);
    // 360만 + 360만 + 1,200만 + 600만 + (2,000만 + 300만) = 4,820만
    expect(total).toBe(48_200_000);
  });

  it('contribution-only accounts still count; none when balance and contribution are both 0', () => {
    const a = [acc('a', [['kodex-200', 1]], 0, 300_000), acc('b', [['tiger-us-sp500', 1]], 0, 100_000)];
    const c = buildComposition(a, etfs);
    expect(c.overall.basis).toBe('firstYear');
    expect(c.overall.slices.map((s) => [s.label, s.share])).toEqual([['코스피200', 0.75], ['S&P500', 0.25]]);
    expect(buildComposition([acc('z', [['kodex-200', 1]])], etfs).overall).toEqual({ basis: 'none', slices: [] });
  });

  it('more than 8 labels: the first 7 keep slots 1..7, the rest are grouped as 기타 in grey', () => {
    const ids = ['kodex-200', 'tiger-us-sp500', 'tiger-us-nasdaq100', 'kodex-kosdaq150', 'tiger-us-dividend-dowjones',
      'kodex-kofr-rate-active', 'kodex-treasury-3y', 'kodex-treasury-10y-active', 'kodex-200-ust-mixed50', 'kodex-tdf2050-active'];
    const a = [acc('a', ids.map((id) => [id, 0.1]), 1000)];
    const c = buildComposition(a, etfs);
    const s = c.accounts[0].slices;
    expect(s).toHaveLength(8);
    expect(s[7]).toMatchObject({ label: OTHER_LABEL, color: OTHER_COLOR });
    expect(s[7].share).toBeCloseTo(0.3, 9);
    expect(s.slice(0, 7).map((x) => x.color)).toEqual([1, 2, 3, 4, 5, 6, 7].map((i) => `var(--series-${i})`));
  });

  it('skips zero weights and empty accounts', () => {
    const c = buildComposition([acc('a', [['kodex-200', 1], ['voo', 0]], 10), acc('e', [], 10)], etfs);
    expect(c.accounts[0].slices.map((s) => s.label)).toEqual(['코스피200']);
    expect(c.accounts[1].slices).toEqual([]);
  });
});
