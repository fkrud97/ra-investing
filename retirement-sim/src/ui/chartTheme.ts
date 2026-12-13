/**
 * 차트 테마 (dataviz 스킬 규칙 반영). 색 값은 index.css의 CSS 사용자 정의 속성에 있고
 * (라이트/다크 각각 prefers-color-scheme로 선택), 차트는 var(--…)만 참조한다.
 *
 * - 범주형 색은 고정 순서 슬롯 1..8. 순환 금지, 색은 엔티티를 따른다(순위가 아니라).
 * - 텍스트(축·범례·툴팁·라벨)는 텍스트 토큰만 쓰고 계열 색을 입지 않는다.
 * - 축은 하나(이중 축 금지). 그리드는 가로 헤어라인만, 회색으로 물러나게.
 * - 선 2px(비교선 1.5px), 점은 호버 시에만(≥8px, 표면색 2px 링). 누적 영역은 표면색 2px 간격.
 * - 기준선은 1.5px 점선(6/4), 보조 텍스트 색, 이름+값 라벨.
 */

export const SERIES_SLOTS = 8;

/** 슬롯 번호(1..8) → 계열 색. 범위를 벗어나면 예외(새 색을 만들지 않는다). */
export function seriesColor(slot: number): string {
  if (!Number.isInteger(slot) || slot < 1 || slot > SERIES_SLOTS) {
    throw new RangeError(`series slot must be 1..${SERIES_SLOTS}, got ${slot}`);
  }
  return `var(--series-${slot})`;
}

export const ink = {
  surface: 'var(--surface)',
  primary: 'var(--text-primary)',
  secondary: 'var(--text-secondary)',
  grid: 'var(--grid)',
  axis: 'var(--axis)',
} as const;

export const marks = {
  /** 기준선(절세+재투자) 2px, 비교선 1.5px */
  lineWidth: 2,
  compareLineWidth: 1.5,
  /** 호버 점 반지름 4 → 지름 8px */
  activeDotRadius: 4,
  ringWidth: 2,
  /** 누적 영역 사이 표면색 간격 */
  surfaceGap: 2,
  /** 넓은 영역은 포화 블록이 되지 않도록 옅게 */
  areaFillOpacity: 0.55,
  referenceLine: { strokeWidth: 1.5, strokeDasharray: '6 4' },
} as const;

export const axisTick = { fill: ink.secondary, fontSize: 12 } as const;

export const chartMargin = { top: 20, right: 16, bottom: 4, left: 8 } as const;

/** 호버 점: 계열 색 채움 + 표면색 링 */
export function activeDot(color: string) {
  return { r: marks.activeDotRadius, fill: color, stroke: ink.surface, strokeWidth: marks.ringWidth };
}

/** 크로스헤어(세로 헤어라인) */
export const crosshair = { stroke: ink.secondary, strokeWidth: 1 } as const;

/** 나이 축 눈금: 5세(구간 40년 초과면 10세) 배수의 깔끔한 값 */
export function ageTicks(min: number, max: number): number[] {
  if (!(max > min)) return [min];
  const step = max - min > 40 ? 10 : 5;
  const out: number[] = [];
  for (let t = Math.ceil(min / step) * step; t <= max; t += step) out.push(t);
  return out;
}
