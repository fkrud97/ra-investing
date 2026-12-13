import { describe, expect, it } from 'vitest';
import { formatKrw, formatPct, formatWon } from '../format';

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
  it('formatKrw decides the unit after rounding', () => {
    expect(formatKrw(99_999_999)).toBe('1.0억');
    expect(formatKrw(99_994_999)).toBe('9,999만');
    expect(formatKrw(9_999.6)).toBe('1만');
    expect(formatKrw(9_999.4)).toBe('9,999원');
    expect(formatKrw(-99_999_999)).toBe('-1.0억');
    expect(formatKrw(-9_999.6)).toBe('-1만');
  });
  it('formatKrw never prints a negative zero', () => {
    expect(formatKrw(-0.4)).toBe('0원');
    expect(formatKrw(-0)).toBe('0원');
    expect(formatKrw(-0.6)).toBe('-1원');
  });
  it('formatPct never prints a negative zero', () => {
    expect(formatPct(-0.0001)).toBe('0.0%');
    expect(formatPct(-0.004, 0)).toBe('0%');
    expect(formatPct(-0.0006)).toBe('-0.1%');
  });
  it('formatWon', () => {
    expect(formatWon(1_234_567.4)).toBe('1,234,567원');
    expect(formatWon(-0.3)).toBe('0원');
    expect(formatWon(-1_500)).toBe('-1,500원');
  });
});
