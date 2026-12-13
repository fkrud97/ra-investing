// @vitest-environment jsdom
import { act, render, renderHook } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../engine', async (importOriginal) => {
  const mod = await importOriginal<typeof import('../../engine')>();
  return { ...mod, compareScenarios: vi.fn(mod.compareScenarios), solveMaxWithdrawal: vi.fn(mod.solveMaxWithdrawal) };
});

import { buildEtfMap, compareScenarios, solveMaxWithdrawal } from '../../engine';
import { ETF_PRESETS } from '../../data/presets';
import { useEtfContext, useSimStore } from '../../state/store';
import { AccountsTab } from '../tabs/AccountsTab';
import { DividendCalendarTab } from '../tabs/DividendCalendarTab';
import { EtfPresetsTab } from '../tabs/EtfPresetsTab';

beforeEach(() => {
  act(() => useSimStore.getState().resetToDefault());
  vi.mocked(compareScenarios).mockClear();
  vi.mocked(solveMaxWithdrawal).mockClear();
});

describe('useEtfContext', () => {
  it('returns the effective ETF map and regulation without running the simulation', () => {
    const { result } = renderHook(() => useEtfContext());
    const sc = useSimStore.getState().scenario;
    expect([...result.current.etfs.keys()]).toEqual([...buildEtfMap(ETF_PRESETS, sc).keys()]);
    expect(result.current.regulation.id).toBe(sc.regulationId);
    expect(compareScenarios).not.toHaveBeenCalled();
  });

  it.each([
    ['AccountsTab', AccountsTab],
    ['EtfPresetsTab', EtfPresetsTab],
    ['DividendCalendarTab', DividendCalendarTab],
  ])('%s does not run compareScenarios', (_n, Tab) => {
    render(<Tab />);
    expect(compareScenarios).not.toHaveBeenCalled();
    expect(solveMaxWithdrawal).not.toHaveBeenCalled();
  });
});
