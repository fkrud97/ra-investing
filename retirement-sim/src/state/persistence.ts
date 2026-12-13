import { parseScenario, type Scenario } from '../engine';

export const STORAGE_KEY = 'ra-retire-sim:v1';

export function loadScenario(storage: Storage): Scenario | null {
  try {
    const raw = storage.getItem(STORAGE_KEY);
    if (raw === null) return null;
    // Structure-only parse: an out-of-range value the UI allowed is kept and surfaced by validateScenario
    // (OUT_OF_RANGE, no simulation run) rather than discarding the user's whole saved scenario.
    const r = parseScenario(JSON.parse(raw), { bounds: false });
    return r.ok ? r.scenario : null;
  } catch {
    return null;
  }
}

export function saveScenario(storage: Storage, s: Scenario): void {
  storage.setItem(STORAGE_KEY, JSON.stringify(s));
}

export function exportScenarioJson(s: Scenario): string {
  return JSON.stringify(s, null, 2);
}

export function importScenarioJson(
  text: string,
): { ok: true; scenario: Scenario } | { ok: false; error: string } {
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch (e) {
    return { ok: false, error: `JSON 형식 오류: ${e instanceof Error ? e.message : String(e)}` };
  }
  return parseScenario(json);
}
