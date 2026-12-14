import { useMemo } from 'react';
import { create } from 'zustand';
import { getRegulation } from '../config/regulation';
import { defaultScenario } from '../data/defaultScenario';
import { ETF_PRESETS } from '../data/presets';
import {
  buildEtfMap, compareScenarios, solveMaxWithdrawal, validateScenario,
  type Account, type AccountKind, type Etf, type Options, type Profile, type RegulationConfig, type Scenario,
} from '../engine';
import { manAge } from '../lib/age';
import { loadScenario, saveScenario } from './persistence';

const SAVE_DELAY_MS = 500;

function getStorage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

export interface SimState {
  scenario: Scenario;
  lastSavedAt: number | null;
  setProfile(p: Partial<Profile>): void;
  setOptions(o: Partial<Options>): void;
  upsertAccount(a: Account): void;
  removeAccount(id: string): void;
  setRegulationId(id: string): void;
  upsertCustomRegulation(r: RegulationConfig): void;
  upsertEtf(e: Etf): void;
  resetEtf(id: string): void;
  replaceScenario(s: Scenario): void;
  resetToDefault(): void;
}

const upsertById = <T extends { id: string }>(list: T[], item: T): T[] =>
  list.some((x) => x.id === item.id) ? list.map((x) => (x.id === item.id ? item : x)) : [...list, item];

/**
 * Remove an account and every reference to it so validation never reports UNKNOWN_REF afterwards.
 * Refund target -> undefined (the engine then uses the first pension account). ISA maturity target -> the first
 * remaining account of the kind the maturity action expects (pension_savings, then dc_irp / taxable_kr), else undefined.
 */
function removeAccountRefs(s: Scenario, id: string): Scenario {
  const rest = s.accounts.filter((a) => a.id !== id);
  const accounts = rest.map((a) => {
    if (a.isaMaturityTargetId !== id) return a;
    const kinds: AccountKind[] =
      (a.isaMaturityAction ?? 'toTaxable') === 'toPension' ? ['pension_savings', 'dc_irp'] : ['taxable_kr'];
    const next = kinds.map((k) => rest.find((x) => x.kind === k && x.id !== a.id)).find(Boolean);
    return { ...a, isaMaturityTargetId: next?.id };
  });
  const options = s.options.refundTargetAccountId === id ? { ...s.options, refundTargetAccountId: undefined } : s.options;
  return { ...s, accounts, options };
}

/** 생년월일이 유효하면 currentAge를 시작 월 1일 기준 만 나이로 맞춘다(엔진은 currentAge만 쓴다). */
function syncAge(p: Profile): Profile {
  if (p.birthDate === undefined) return p;
  const age = manAge(p.birthDate, p.startYear, p.startMonth);
  return age === null || age === p.currentAge ? p : { ...p, currentAge: age };
}

const withSyncedAge = (s: Scenario): Scenario => {
  const profile = syncAge(s.profile);
  return profile === s.profile ? s : { ...s, profile };
};

export const useSimStore = create<SimState>()((set) => {
  const patch = (f: (s: Scenario) => Scenario) => set((st) => ({ scenario: f(st.scenario) }));
  const storage = getStorage();
  return {
    scenario: withSyncedAge((storage && loadScenario(storage)) ?? defaultScenario),
    lastSavedAt: null,
    setProfile: (p) =>
      patch((s) => {
        const profile = { ...s.profile, ...p };
        if ('birthDate' in p && p.birthDate === undefined) delete profile.birthDate;
        const dateChanged = 'birthDate' in p || 'startYear' in p || 'startMonth' in p;
        return { ...s, profile: dateChanged ? syncAge(profile) : profile };
      }),
    setOptions: (o) => patch((s) => ({ ...s, options: { ...s.options, ...o } })),
    upsertAccount: (a) => patch((s) => ({ ...s, accounts: upsertById(s.accounts, a) })),
    removeAccount: (id) => patch((s) => removeAccountRefs(s, id)),
    setRegulationId: (id) => patch((s) => ({ ...s, regulationId: id })),
    upsertCustomRegulation: (r) =>
      patch((s) => ({ ...s, customRegulations: upsertById(s.customRegulations, r) })),
    upsertEtf: (e) =>
      patch((s) => {
        const preset = ETF_PRESETS.find((p) => p.id === e.id);
        if (!preset) return { ...s, customEtfs: upsertById(s.customEtfs, e) };
        const diff: Record<string, unknown> = {};
        for (const k of Object.keys(e) as (keyof Etf)[]) {
          if (JSON.stringify(e[k]) !== JSON.stringify(preset[k])) diff[k] = e[k];
        }
        const etfOverrides = { ...s.etfOverrides };
        if (Object.keys(diff).length === 0) delete etfOverrides[e.id];
        else etfOverrides[e.id] = diff as Partial<Etf>;
        return { ...s, etfOverrides };
      }),
    resetEtf: (id) =>
      patch((s) => {
        const etfOverrides = { ...s.etfOverrides };
        delete etfOverrides[id];
        return { ...s, etfOverrides, customEtfs: s.customEtfs.filter((e) => e.id !== id) };
      }),
    replaceScenario: (s) => set({ scenario: withSyncedAge(s) }),
    resetToDefault: () => set({ scenario: defaultScenario }),
  };
});

// 변경 시 500ms 디바운스 저장 (UI 레이어: 타이머/Date 허용)
let saveTimer: ReturnType<typeof setTimeout> | undefined;

function saveNow(): void {
  const storage = getStorage();
  if (!storage) return;
  try {
    saveScenario(storage, useSimStore.getState().scenario);
    useSimStore.setState({ lastSavedAt: Date.now() });
  } catch {
    /* 저장 실패(용량/권한)는 무시 */
  }
}

/** 대기 중인 디바운스 저장이 있으면 즉시 실행한다. */
export function flushPendingSave(): void {
  if (saveTimer === undefined) return;
  clearTimeout(saveTimer);
  saveTimer = undefined;
  saveNow();
}

useSimStore.subscribe((state, prev) => {
  if (state.scenario === prev.scenario) return;
  if (!getStorage()) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    saveTimer = undefined;
    saveNow();
  }, SAVE_DELAY_MS);
});

// 탭 닫기/이동 시 마지막 변경을 잃지 않도록 즉시 저장 (브라우저 환경에서만)
if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('pagehide', flushPendingSave);
}
if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') flushPendingSave();
  });
}

/** Effective ETF map and regulation only — for tabs that do not need the simulation (no compareScenarios). */
export function useEtfContext(): { etfs: Map<string, Etf>; regulation: RegulationConfig } {
  const regulationId = useSimStore((s) => s.scenario.regulationId);
  const customRegulations = useSimStore((s) => s.scenario.customRegulations);
  const customEtfs = useSimStore((s) => s.scenario.customEtfs);
  const etfOverrides = useSimStore((s) => s.scenario.etfOverrides);
  const etfs = useMemo(
    () => buildEtfMap(ETF_PRESETS, { customEtfs, etfOverrides }),
    [customEtfs, etfOverrides],
  );
  const regulation = useMemo(() => getRegulation(regulationId, customRegulations), [regulationId, customRegulations]);
  return useMemo(() => ({ etfs, regulation }), [etfs, regulation]);
}

export function useSimulation() {
  const scenario = useSimStore((s) => s.scenario);
  return useMemo(() => {
    const etfs = buildEtfMap(ETF_PRESETS, scenario);
    const regulation = getRegulation(scenario.regulationId, scenario.customRegulations);
    return {
      result: compareScenarios(scenario, ETF_PRESETS),
      validation: validateScenario(scenario, etfs, regulation),
      etfs,
      regulation,
    };
  }, [scenario]);
}

export function useMaxWithdrawal(): number {
  const scenario = useSimStore((s) => s.scenario);
  return useMemo(() => solveMaxWithdrawal(scenario, ETF_PRESETS), [scenario]);
}
