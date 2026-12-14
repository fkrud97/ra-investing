import { useEffect, useId, useRef, useState, type KeyboardEvent, type RefObject } from 'react';

export interface MenuAction { id: string; label: string; onSelect(): void; /** 실행 후 메뉴 버튼으로 포커스를 돌릴지(기본 true) */ returnFocus?: boolean }

interface Props {
  actions: MenuAction[];
  note?: string;
  /** 바깥(예: 파일 선택 후)에서 메뉴 버튼으로 포커스를 돌릴 때 쓰는 ref */
  buttonRef?: RefObject<HTMLButtonElement | null>;
}

/** 머리의 "더보기(⋯)" 메뉴 버튼. WAI-ARIA menu button 패턴: 화살표·Home/End 이동, Esc 닫고 포커스 복귀, 바깥 클릭 닫기. */
export function MoreMenu({ actions, note, buttonRef: externalRef }: Props) {
  const [open, setOpen] = useState(false);
  const [initial, setInitial] = useState<'first' | 'last'>('first');
  const menuId = useId();
  const noteId = useId();
  const wrapRef = useRef<HTMLDivElement>(null);
  const ownRef = useRef<HTMLButtonElement>(null);
  const buttonRef = externalRef ?? ownRef;
  const itemRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const close = (focusButton: boolean) => {
    setOpen(false);
    if (focusButton) buttonRef.current?.focus();
  };

  useEffect(() => {
    if (!open) return;
    itemRefs.current[initial === 'first' ? 0 : actions.length - 1]?.focus();
    const onPointerDown = (e: Event) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [open, initial, actions.length]);

  const openWith = (where: 'first' | 'last') => {
    setInitial(where);
    setOpen(true);
  };

  const onButtonKey = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      openWith(e.key === 'ArrowDown' ? 'first' : 'last');
    }
  };

  const onItemKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    const n = actions.length;
    let next: number | null = null;
    if (e.key === 'ArrowDown') next = (i + 1) % n;
    else if (e.key === 'ArrowUp') next = (i - 1 + n) % n;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = n - 1;
    else if (e.key === 'Escape') {
      e.preventDefault();
      close(true);
      return;
    } else if (e.key === 'Tab') {
      setOpen(false);
      return;
    }
    if (next === null) return;
    e.preventDefault();
    itemRefs.current[next]?.focus();
  };

  return (
    <div ref={wrapRef} className="relative">
      <button
        ref={buttonRef}
        type="button"
        className="btn btn-sm min-w-11"
        aria-label="더보기"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => (open ? close(false) : openWith('first'))}
        onKeyDown={onButtonKey}
      >
        <span aria-hidden="true" className="text-[1.125rem] leading-none tracking-[0.05em]">⋯</span>
        <span aria-hidden="true" className="hidden sm:inline">더보기</span>
      </button>
      {open && (
        <div className="panel absolute right-0 top-[calc(100%+0.375rem)] z-30 w-[17.5rem] max-w-[calc(100vw-2rem)] py-1.5 shadow-[0_6px_24px_rgba(0,0,0,0.12)]">
          <div id={menuId} role="menu" aria-label="더보기" aria-describedby={note ? noteId : undefined} className="flex flex-col">
            {actions.map((a, i) => (
              <button
                key={a.id}
                ref={(el) => {
                  itemRefs.current[i] = el;
                }}
                type="button"
                role="menuitem"
                tabIndex={-1}
                className="flex min-h-11 w-full cursor-pointer items-center px-3.5 text-left text-[0.9375rem] hover:bg-[var(--surface-muted)] focus-visible:bg-[var(--surface-muted)] focus-visible:outline-offset-[-2px]"
                onClick={() => {
                  close(a.returnFocus ?? true);
                  a.onSelect();
                }}
                onKeyDown={(e) => onItemKey(e, i)}
              >
                {a.label}
              </button>
            ))}
          </div>
          {note && (
            <p id={noteId} className="mx-3.5 mt-1.5 border-t border-[var(--border)] pt-2 pb-1 text-[0.8125rem] leading-snug text-[var(--text-secondary)]">
              {note}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
