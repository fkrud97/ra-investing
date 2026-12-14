import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { exportScenarioJson, importScenarioJson } from '../state/persistence';
import { useSimStore } from '../state/store';
import { formatKrw } from '../lib/format';
import { MoreMenu } from './components/MoreMenu';
import { StatusIcon } from './components/WarningList';

export interface TabDef { id: string; title: string }

interface Props {
  tabs: TabDef[];
  activeId: string;
  onSelect(id: string): void;
  children: ReactNode;
}

function formatTime(ms: number): string {
  const d = new Date(ms);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

function downloadJson(text: string, filename: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/** 현재 시나리오 요약 칩: 만 나이 · 은퇴 나이 · 목표 월 인출액(실질). 모바일은 짧게. */
function ScenarioChips() {
  const currentAge = useSimStore((s) => s.scenario.profile.currentAge);
  const retirementAge = useSimStore((s) => s.scenario.profile.retirementAge);
  const target = useSimStore((s) => s.scenario.options.targetMonthlyWithdrawalReal);
  return (
    <ul aria-label="현재 시나리오 요약" className="mt-0.5 flex flex-wrap gap-1.5">
      <li className="badge">만 {currentAge}세</li>
      <li className="badge">은퇴 {retirementAge}세</li>
      <li className="badge">
        <span className="hidden sm:inline">목표&nbsp;</span>월 {formatKrw(target)}(실질)
      </li>
    </ul>
  );
}

export function Layout({ tabs, activeId, onSelect, children }: Props) {
  const lastSavedAt = useSimStore((s) => s.lastSavedAt);
  const [importError, setImportError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const menuButtonRef = useRef<HTMLButtonElement>(null);

  // 파일 선택 창을 취소해도 포커스가 사라지지 않도록 더보기 버튼으로 되돌린다.
  useEffect(() => {
    const input = fileRef.current;
    if (!input) return;
    const onCancel = () => menuButtonRef.current?.focus();
    input.addEventListener('cancel', onCancel);
    return () => input.removeEventListener('cancel', onCancel);
  }, []);
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const onImport = async (file: File | undefined) => {
    if (!file) return;
    try {
      const r = importScenarioJson(await file.text());
      if (r.ok) {
        useSimStore.getState().replaceScenario(r.scenario);
        setImportError(null);
      } else {
        setImportError(r.error);
      }
    } catch (e) {
      setImportError(e instanceof Error ? `파일을 읽을 수 없습니다: ${e.message}` : '파일을 읽을 수 없습니다.');
    }
    if (fileRef.current) fileRef.current.value = '';
    menuButtonRef.current?.focus();
  };

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    let next: number | null = null;
    if (e.key === 'ArrowRight') next = (i + 1) % tabs.length;
    else if (e.key === 'ArrowLeft') next = (i - 1 + tabs.length) % tabs.length;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = tabs.length - 1;
    if (next === null) return;
    e.preventDefault();
    onSelect(tabs[next].id);
    tabRefs.current[tabs[next].id]?.focus();
  };

  return (
    <div className="min-h-screen">
      <header className="border-b border-[var(--border)] bg-[var(--surface)]">
        <div className="mx-auto max-w-[90rem] px-4 sm:px-6">
          <div className="flex items-start justify-between gap-x-4 gap-y-2 pt-3 pb-1">
            <div className="flex min-w-0 flex-col gap-1">
              <h1 className="text-[1.0625rem] font-semibold leading-snug tracking-[-0.01em]">한국형 다계좌 ETF 은퇴 시뮬레이터</h1>
              <p className="hidden text-[0.8125rem] text-[var(--text-secondary)] sm:block">
                계좌 배치와 ETF 선택에 따라 은퇴 자산·세금·월 인출액이 얼마나 달라지는지 계산합니다.
              </p>
              <ScenarioChips />
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <span className="text-[0.75rem] text-[var(--text-secondary)] sm:text-[0.8125rem]" aria-live="polite">
                {lastSavedAt === null ? '자동 저장' : `저장됨 ${formatTime(lastSavedAt)}`}
              </span>
              <MoreMenu
                buttonRef={menuButtonRef}
                note="앱 데이터를 지우면 시나리오가 사라집니다. JSON으로 백업해 두세요."
                actions={[
                  {
                    id: 'export',
                    label: '내보내기(JSON 백업)',
                    onSelect: () => downloadJson(exportScenarioJson(useSimStore.getState().scenario), 'retirement-scenario.json'),
                  },
                  { id: 'import', label: '가져오기', returnFocus: false, onSelect: () => fileRef.current?.click() },
                  {
                    id: 'reset',
                    label: '초기화',
                    onSelect: () => {
                      if (window.confirm('현재 시나리오를 예시 기본값으로 되돌릴까요?')) useSimStore.getState().resetToDefault();
                    },
                  },
                ]}
              />
              <input
                ref={fileRef}
                type="file"
                accept="application/json,.json"
                aria-label="시나리오 가져오기"
                className="sr-only"
                tabIndex={-1}
                onChange={(e) => void onImport(e.target.files?.[0])}
              />
            </div>
          </div>

          <div
            role="tablist"
            aria-label="화면"
            className="-mx-4 flex overflow-x-auto px-4 [scrollbar-width:none] sm:-mx-6 sm:px-6"
          >
            {tabs.map((t, i) => {
              const selected = t.id === activeId;
              return (
                <button
                  key={t.id}
                  ref={(el) => {
                    tabRefs.current[t.id] = el;
                  }}
                  type="button"
                  role="tab"
                  id={`tab-${t.id}`}
                  aria-selected={selected}
                  aria-controls={selected ? `panel-${t.id}` : undefined}
                  tabIndex={selected ? 0 : -1}
                  className={`relative shrink-0 cursor-pointer whitespace-nowrap px-3 pt-2.5 pb-3 text-[0.9375rem] outline-offset-[-2px] after:absolute after:inset-x-3 after:bottom-0 after:h-0.5 after:rounded-full first:pl-0 first:after:left-0 ${
                    selected
                      ? 'font-semibold text-[var(--text-primary)] after:bg-[var(--accent)]'
                      : 'font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] after:bg-transparent'
                  }`}
                  onClick={() => onSelect(t.id)}
                  onKeyDown={(e) => onTabKey(e, i)}
                >
                  {t.title}
                </button>
              );
            })}
          </div>
        </div>
      </header>

      <div className="mx-auto flex max-w-[90rem] flex-col gap-6 px-4 pt-6 pb-16 sm:px-6">
        {importError && (
          <div
            role="alert"
            className="flex items-start justify-between gap-3 rounded-lg bg-[var(--critical-wash)] px-4 py-3 text-[0.875rem]"
          >
            <span className="flex gap-2">
              <StatusIcon tone="critical" />
              <span>
                <strong className="font-semibold text-[var(--critical-text)]">가져오기 실패:</strong> {importError}
                <span className="block text-[var(--text-secondary)]">기존 시나리오는 그대로 유지됩니다. 파일 내용을 확인한 뒤 다시 가져오세요.</span>
              </span>
            </span>
            <button type="button" className="btn-text touch-target text-[var(--text-secondary)]" aria-label="오류 닫기" onClick={() => setImportError(null)}>
              ✕
            </button>
          </div>
        )}

        <main>
          <div
            role="tabpanel"
            id={`panel-${activeId}`}
            aria-labelledby={`tab-${activeId}`}
            tabIndex={0}
            className="rounded-sm focus-visible:outline-offset-4"
          >
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}
