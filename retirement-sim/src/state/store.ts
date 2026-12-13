import { useMemo } from 'react';
import { create } from 'zustand';
import { getRegulation } from '../config/regulation';
import { defaultScenario } from '../data/defaultScenario';
import { ETF_PRESETS } from '../data/presets';
import {
  buildEtfMap, compareScenarios, solveMaxWithdrawal, validateScenario,
  type Account, type Etf, type Options, type Profile, type RegulationConfig, type Scenario,
} from '../engine';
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

export const useSimStore = create<SimState>()((set) => {
  const patch = (f: (s: Scenario) => Scenario) => set((st) => ({ scenario: f(st.scenario) }));
  const storage = getStorage();
  return {
    scenario: (storage && loadScenario(storage)) ?? defaultScenario,
    lastSavedAt: null,
    setProfile: (p) => patch((s) => ({ ...s, profile: { ...s.profile, ...p } })),
    setOptions: (o) => patch((s) => ({ ...s, options: { ...s.options, ...o } })),
    upsertAccount: (a) => patch((s) => ({ ...s, accounts: upsertById(s.accounts, a) })),
    removeAccount: (id) => patch((s) => ({ ...s, accounts: s.accounts.filter((a) => a.id !== id) })),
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
    replaceScenario: (s) => set({ scenario: s }),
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
