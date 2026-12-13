// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest';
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
  it('flushes on visibilitychange when the document becomes hidden', () => {
    localStorage.clear();
    useSimStore.getState().setProfile({ currentAge: 42 });
    const spy = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
    document.dispatchEvent(new Event('visibilitychange'));
    spy.mockRestore();
    expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null').profile.currentAge).toBe(42);
  });
  it('does not flush on visibilitychange while visible', () => {
    localStorage.clear();
    useSimStore.getState().setProfile({ currentAge: 43 });
    document.dispatchEvent(new Event('visibilitychange'));
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
    window.dispatchEvent(new Event('pagehide'));
  });
});
