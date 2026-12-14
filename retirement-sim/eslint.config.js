import js from '@eslint/js';
import globals from 'globals';
import tseslint from 'typescript-eslint';

const PURE_FILES = ['src/engine/**/*.ts', 'src/config/**/*.ts'];

export default tseslint.config(
  { ignores: ['dist', 'node_modules', 'android'] },
  {
    files: ['**/*.{ts,tsx}'],
    extends: [js.configs.recommended, ...tseslint.configs.recommended],
    languageOptions: { ecmaVersion: 2023, globals: { ...globals.browser, ...globals.node } },
  },
  {
    // 엔진/설정은 순수 TS: UI 라이브러리 import 및 비결정적 API 금지
    files: PURE_FILES,
    rules: {
      'no-restricted-imports': [
        'error',
        {
          paths: ['react', 'react-dom', 'zustand', 'recharts'].map((name) => ({
            name,
            message: 'engine/config must stay pure TS (no UI libraries).',
          })),
          patterns: [
            { group: ['react/*', 'react-dom/*', 'zustand/*', 'recharts/*'], message: 'engine/config must stay pure TS.' },
          ],
        },
      ],
      'no-restricted-syntax': [
        'error',
        {
          selector: "MemberExpression[object.name='Date'][property.name='now']",
          message: 'Date.now is forbidden in engine/config (determinism).',
        },
        {
          selector: "NewExpression[callee.name='Date']",
          message: 'new Date() is forbidden in engine/config (determinism).',
        },
        {
          selector: "MemberExpression[object.name='Math'][property.name='random']",
          message: 'Math.random is forbidden in engine/config (determinism).',
        },
      ],
    },
  },
);
