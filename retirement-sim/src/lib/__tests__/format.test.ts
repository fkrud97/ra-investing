import { describe, expect, it } from 'vitest';
import { formatKrw, formatPct } from '../format';

describe('format', () => {
  it('formatKrw', () => {
    expect(formatKrw(1_234_000_000)).toBe('12.3억');
    expect(formatKrw(10_000_000_000)).toBe('100.0억');
    expect(formatKrw(12_340_000)).toBe('1,234만');
    expect(formatKrw(123_450_000)).toBe('1.2억');
    expect(formatKrw(9_999)).toBe('9,999원');
    expect(formatKrw(0)).toBe('0원');
    expect(formatKrw(-1_234_000_000)).toBe('-12.3억');
    expect(formatKrw(-12_340_000)).toBe('-1,234만');
    expect(formatKrw(1_234_567_890_000)).toBe('12,345.7억');
  });
  it('formatPct', () => {
    expect(formatPct(0.0525)).toBe('5.3%');
    expect(formatPct(0.5, 0)).toBe('50%');
    expect(formatPct(-0.012, 2)).toBe('-1.20%');
  });
});
