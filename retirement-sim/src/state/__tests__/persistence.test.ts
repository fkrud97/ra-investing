import { describe, expect, it } from 'vitest';
import { defaultScenario as def } from '../../data/defaultScenario';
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
  it('a stored out-of-range scenario is not loaded (falls back instead of hanging)', () => {
    const st = memStorage();
    st.setItem(STORAGE_KEY, JSON.stringify(huge));
    expect(loadScenario(st)).toBeNull();
  });
});
