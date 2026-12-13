import { describe, expect, it } from 'vitest';
import { defaultScenario as def } from '../../data/defaultScenario';
import { ETF_PRESETS } from '../../data/presets';
import { getRegulation } from '../../config/regulation';
import { buildEtfMap, validateScenario } from '../../engine';
import {
  STORAGE_KEY, exportScenarioJson, importScenarioJson, loadScenario, saveScenario,
} from '../persistence';

function memStorage(): Storage {
  const m = new Map<string, string>();
  return {
    get length() { return m.size; },
    clear: () => m.clear(),
    key: (i: number) => [...m.keys()][i] ?? null,
    getItem: (k: string) => m.get(k) ?? null,
    setItem: (k: string, v: string) => { m.set(k, v); },
    removeItem: (k: string) => { m.delete(k); },
  };
}

describe('persistence', () => {
  it('round-trips JSON', () => {
    expect(importScenarioJson(exportScenarioJson(def))).toEqual({ ok: true, scenario: def });
  });
  it('rejects bad JSON and old schema', () => {
    expect(importScenarioJson('{bad').ok).toBe(false);
    expect(importScenarioJson(JSON.stringify({ schemaVersion: 2 })).ok).toBe(false);
  });
  it('save/load', () => {
    const st = memStorage();
    expect(loadScenario(st)).toBeNull();
    saveScenario(st, def);
    expect(loadScenario(st)).toEqual(def);
    st.setItem(STORAGE_KEY, '{corrupt');
    expect(loadScenario(st)).toBeNull();
    st.setItem(STORAGE_KEY, JSON.stringify({ schemaVersion: 1 }));
    expect(loadScenario(st)).toBeNull();
  });
});

describe('persistence bounds', () => {
  const huge = { ...def, profile: { ...def.profile, endAge: 1e7 } };
  it('import rejects an out-of-range scenario with the zod message', () => {
    const r = importScenarioJson(JSON.stringify(huge));
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toContain('profile.endAge');
  });
  it('a stored out-of-range scenario is kept (not silently discarded) and validateScenario reports it fast', () => {
    const st = memStorage();
    st.setItem(STORAGE_KEY, JSON.stringify(huge));
    const loaded = loadScenario(st);
    expect(loaded?.profile.endAge).toBe(1e7);
    const t0 = performance.now();
    const v = validateScenario(loaded!, buildEtfMap(ETF_PRESETS, loaded!), getRegulation(loaded!.regulationId, loaded!.customRegulations));
    expect(v.errors.some((e) => e.code === 'OUT_OF_RANGE')).toBe(true);
    expect(performance.now() - t0).toBeLessThan(200);
  });
  it('a UI-reachable out-of-range value (ISA cycle 1년) survives reload', () => {
    const st = memStorage();
    const s = { ...def, accounts: def.accounts.map((a) => (a.kind === 'isa' ? { ...a, isaCycleYears: 1 } : a)) };
    saveScenario(st, s);
    expect(loadScenario(st)).toEqual(s);
  });
  it('structurally broken saves still fall back', () => {
    const st = memStorage();
    st.setItem(STORAGE_KEY, JSON.stringify({ ...def, profile: { ...def.profile, endAge: 'x' } }));
    expect(loadScenario(st)).toBeNull();
  });
});
