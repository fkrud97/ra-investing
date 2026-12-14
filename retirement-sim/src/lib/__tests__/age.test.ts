import { describe, expect, it } from 'vitest';
import { birthYearOf, manAge, manAgeOn, parseBirthDate } from '../age';

describe('manAge (만 나이 at the 1st of the start month)', () => {
  it('counts a birthday as passed only from the birthday itself', () => {
    expect(manAge('1991-06-15', 2027, 1)).toBe(35);
    expect(manAge('1991-06-15', 2027, 6)).toBe(35); // 2027-06-01 < 06-15
    expect(manAge('1991-06-15', 2027, 7)).toBe(36);
    expect(manAge('1991-01-01', 2027, 1)).toBe(36); // birthday on the reference day counts
    expect(manAge('1991-01-02', 2027, 1)).toBe(35);
  });
  it('born on the reference day is 0; born after it is invalid (null)', () => {
    expect(manAge('2027-01-01', 2027, 1)).toBe(0);
    expect(manAge('2027-01-02', 2027, 1)).toBeNull();
    expect(manAge('2030-05-05', 2027, 1)).toBeNull();
  });
  it('rejects malformed or non-existent dates', () => {
    for (const s of ['', 'abc', '1991-13-01', '1991-02-30', '1991-6-15', '1991/06/15', '2023-02-29']) {
      expect(manAge(s, 2027, 1), s).toBeNull();
    }
    expect(parseBirthDate('2024-02-29')).toEqual({ y: 2024, m: 2, d: 29 });
  });
  it('2/29 birthdays: in a non-leap year the birthday counts as passed on 2/28', () => {
    expect(manAgeOn('2000-02-29', 2027, 2, 27)).toBe(26);
    expect(manAgeOn('2000-02-29', 2027, 2, 28)).toBe(27);
    expect(manAgeOn('2000-02-29', 2028, 2, 28)).toBe(27); // leap year: 2/29 exists
    expect(manAgeOn('2000-02-29', 2028, 2, 29)).toBe(28);
    expect(manAge('2000-02-29', 2027, 3)).toBe(27);
  });
  it('birthYearOf', () => {
    expect(birthYearOf('1991-06-15')).toBe(1991);
    expect(birthYearOf('nope')).toBeNull();
  });
});

describe('manAge bounds', () => {
  it('returns null for an implausible age above INPUT_BOUNDS.age.max (typo like 0991)', () => {
    expect(manAge('0991-06-15', 2027, 1)).toBeNull();
    expect(manAge('1900-01-01', 2027, 1)).toBeNull();
    expect(manAge('1907-01-02', 2027, 1)).toBe(119);
  });
});
