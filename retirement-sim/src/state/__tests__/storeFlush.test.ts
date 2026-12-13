// @vitest-environment jsdom
import { describe, expect, it } from 'vitest';
import { STORAGE_KEY } from '../persistence';
import { useSimStore } from '../store';

describe('store save flush', () => {
  it('writes the pending debounced save immediately on pagehide', () => {
    localStorage.clear();
    useSimStore.getState().setProfile({ currentAge: 41 });
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
    window.dispatchEvent(new Event('pagehide'));
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null');
    expect(saved.profile.currentAge).toBe(41);
    expect(useSimStore.getState().lastSavedAt).not.toBeNull();
  });
  it('pagehide without pending changes writes nothing', () => {
    localStorage.clear();
    window.dispatchEvent(new Event('pagehide'));
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
  });
});
