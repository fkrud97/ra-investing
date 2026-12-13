// Vitest 공통 setup: jest-dom 매처 등록. DOM이 있는(jsdom) 테스트 파일에서만 RTL cleanup을 건다.
// 엔진/상태 테스트는 기본 환경(node)에서 그대로 실행된다.
import '@testing-library/jest-dom/vitest';
import { afterEach } from 'vitest';

if (typeof document !== 'undefined') {
  const { cleanup } = await import('@testing-library/react');
  afterEach(cleanup);
}
