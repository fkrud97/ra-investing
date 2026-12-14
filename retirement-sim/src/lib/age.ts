/** 생년월일(YYYY-MM-DD) → 만 나이. 엔진에서는 Date를 쓰지 않으므로 날짜 계산은 여기(lib)에서 한다. */

import { INPUT_BOUNDS } from '../engine';

export interface Ymd { y: number; m: number; d: number }

const isLeap = (y: number): boolean => (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
const daysIn = (y: number, m: number): number => [31, isLeap(y) ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1];

/** 'YYYY-MM-DD' 형식이고 실제로 있는 날짜면 {y,m,d}, 아니면 null. */
export function parseBirthDate(s: string): Ymd | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
  if (!match) return null;
  const [y, m, d] = [Number(match[1]), Number(match[2]), Number(match[3])];
  if (m < 1 || m > 12 || d < 1 || d > daysIn(y, m)) return null;
  return { y, m, d };
}

export function birthYearOf(s: string): number | null {
  return parseBirthDate(s)?.y ?? null;
}

/**
 * 기준일(ry-rm-rd) 당일의 만 나이. 기준일에 생일이 지났거나 당일이면 한 살 더한다.
 * 2/29 생일: 평년에는 2/28이 지나면 생일이 지난 것으로 본다(3/1로 보는 해석도 있어 민법 해석상 다툼이 있음).
 * 잘못된 날짜이거나 기준일보다 뒤에 태어났으면 null.
 */
export function manAgeOn(birthDate: string, ry: number, rm: number, rd: number): number | null {
  const b = parseBirthDate(birthDate);
  if (!b) return null;
  const bDay = b.m === 2 && b.d === 29 && !isLeap(ry) ? 28 : b.d;
  const passed = rm > b.m || (rm === b.m && rd >= bDay);
  const age = ry - b.y - (passed ? 0 : 1);
  // 오타(예: 0991년생)로 터무니없는 나이가 숨은 currentAge에 들어가지 않도록 입력 범위 밖이면 null
  return age < 0 || age > INPUT_BOUNDS.age.max ? null : age;
}

/** 시뮬레이션 시작 월 1일(startYear-startMonth-01) 기준 만 나이. */
export function manAge(birthDate: string, startYear: number, startMonth: number): number | null {
  return manAgeOn(birthDate, startYear, startMonth, 1);
}
