import { beforeEach, describe, expect, it } from 'vitest';
import { ETF_PRESETS } from '../../data/presets';
import { defaultScenario } from '../../data/defaultScenario';
import { useSimStore } from '../store';

describe('store', () => {
  beforeEach(() => useSimStore.getState().resetToDefault());
  it('setProfile merges', () => {
    useSimStore.getState().setProfile({ currentAge: 40 });
    expect(useSimStore.getState().scenario.profile.currentAge).toBe(40);
    expect(useSimStore.getState().scenario.profile.endAge).toBe(defaultScenario.profile.endAge);
  });
  it('upsertEtf stores diff for preset, resetEtf removes', () => {
    const p = ETF_PRESETS[0];
    useSimStore.getState().upsertEtf({ ...p, totalFee: p.totalFee + 0.01 });
    expect(useSimStore.getState().scenario.etfOverrides[p.id]).toEqual({ totalFee: p.totalFee + 0.01 });
    expect(useSimStore.getState().scenario.customEtfs).toHaveLength(0);
    useSimStore.getState().resetEtf(p.id);
    expect(useSimStore.getState().scenario.etfOverrides[p.id]).toBeUndefined();
  });
  it('upsertEtf custom', () => {
    const c = { ...ETF_PRESETS[0], id: 'my-etf' };
    useSimStore.getState().upsertEtf(c);
    useSimStore.getState().upsertEtf({ ...c, name: 'x' });
    expect(useSimStore.getState().scenario.customEtfs).toEqual([{ ...c, name: 'x' }]);
    useSimStore.getState().resetEtf('my-etf');
    expect(useSimStore.getState().scenario.customEtfs).toHaveLength(0);
  });
  it('account upsert/remove, regulation', () => {
    const a = defaultScenario.accounts[0];
    useSimStore.getState().upsertAccount({ ...a, label: 'z' });
    expect(useSimStore.getState().scenario.accounts[0].label).toBe('z');
    useSimStore.getState().removeAccount(a.id);
    expect(useSimStore.getState().scenario.accounts.find((x) => x.id === a.id)).toBeUndefined();
    useSimStore.getState().setRegulationId('irp-relaxed-hypothetical');
    expect(useSimStore.getState().scenario.regulationId).toBe('irp-relaxed-hypothetical');
  });
});
