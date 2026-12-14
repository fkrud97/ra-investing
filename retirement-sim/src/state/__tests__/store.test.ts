import { beforeEach, describe, expect, it } from 'vitest';
import { ETF_PRESETS } from '../../data/presets';
import { defaultScenario } from '../../data/defaultScenario';
import { getRegulation } from '../../config/regulation';
import { buildEtfMap, validateScenario, type Scenario } from '../../engine';
import { useSimStore } from '../store';

const compareErrors = (s: Scenario) =>
  validateScenario(s, buildEtfMap(ETF_PRESETS, s), getRegulation(s.regulationId, s.customRegulations)).errors
    .filter((e) => e.code === 'UNKNOWN_REF');

describe('store', () => {
  beforeEach(() => useSimStore.getState().resetToDefault());
  it('setProfile merges', () => {
    useSimStore.getState().setProfile({ currentAge: 40 });
    expect(useSimStore.getState().scenario.profile.currentAge).toBe(40);
    expect(useSimStore.getState().scenario.profile.endAge).toBe(defaultScenario.profile.endAge);
  });
  it('setProfile with birthDate keeps currentAge in sync (만 나이 at the start month)', () => {
    useSimStore.getState().setProfile({ birthDate: '1980-03-10' });
    expect(useSimStore.getState().scenario.profile).toMatchObject({ birthDate: '1980-03-10', currentAge: 46 });
    useSimStore.getState().setProfile({ startMonth: 4 });
    expect(useSimStore.getState().scenario.profile.currentAge).toBe(47);
    useSimStore.getState().setProfile({ birthDate: '2099-01-01' }); // invalid (future): keep the last valid age
    expect(useSimStore.getState().scenario.profile.currentAge).toBe(47);
    useSimStore.getState().setProfile({ birthDate: undefined });
    expect(useSimStore.getState().scenario.profile.birthDate).toBeUndefined();
    expect(useSimStore.getState().scenario.profile.currentAge).toBe(47);
  });
  it('replaceScenario derives currentAge from a valid birthDate; old data without it is kept as is', () => {
    const s = { ...defaultScenario, profile: { ...defaultScenario.profile, birthDate: '1970-12-31', currentAge: 20 } };
    useSimStore.getState().replaceScenario(s);
    expect(useSimStore.getState().scenario.profile.currentAge).toBe(56);
    const old = { ...defaultScenario, profile: { ...defaultScenario.profile, currentAge: 41 } };
    delete old.profile.birthDate;
    useSimStore.getState().replaceScenario(old);
    expect(useSimStore.getState().scenario.profile.currentAge).toBe(41);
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
  it('removeAccount clears references: refund target -> engine default, ISA target -> next matching account', () => {
    const st = useSimStore.getState();
    st.upsertAccount({ id: 'ps2', kind: 'pension_savings', label: 'ps2', initialBalance: 0, monthlyContribution: 0, holdings: [] });
    useSimStore.getState().removeAccount('pension-savings');
    const s = useSimStore.getState().scenario;
    expect(s.options.refundTargetAccountId).toBeUndefined();
    expect(s.accounts.find((a) => a.id === 'isa')!.isaMaturityTargetId).toBe('ps2');
    useSimStore.getState().removeAccount('ps2');
    const s2 = useSimStore.getState().scenario;
    // no pension_savings left -> falls back to the remaining DC/IRP pension account
    expect(s2.accounts.find((a) => a.id === 'isa')!.isaMaturityTargetId).toBe('dc');
    useSimStore.getState().removeAccount('dc');
    expect(useSimStore.getState().scenario.accounts.find((a) => a.id === 'isa')!.isaMaturityTargetId).toBeUndefined();
    expect(compareErrors(s2)).toEqual([]);
  });
  it('removeAccount keeps references to other accounts', () => {
    useSimStore.getState().removeAccount('taxable-kr');
    const s = useSimStore.getState().scenario;
    expect(s.options.refundTargetAccountId).toBe('pension-savings');
    expect(s.accounts.find((a) => a.id === 'isa')!.isaMaturityTargetId).toBe('pension-savings');
  });
});
