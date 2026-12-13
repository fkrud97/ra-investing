import type { ReactNode } from 'react';

interface Props {
  title: string;
  /** 한 줄 설명 */
  description?: ReactNode;
  /** 오른쪽(모바일은 아래) 보조 내용 */
  aside?: ReactNode;
}

/** 모든 탭 공통 머리: 탭 제목 + 한 줄 설명. */
export function PageHeader({ title, description, aside }: Props) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
      <div className="flex min-w-0 max-w-[82ch] flex-col gap-1">
        <h2 className="text-[1.375rem] font-semibold leading-tight tracking-[-0.01em]">{title}</h2>
        {description && <p className="text-[0.875rem] text-[var(--text-secondary)]">{description}</p>}
      </div>
      {aside && <div className="text-[0.8125rem] text-[var(--text-secondary)]">{aside}</div>}
    </header>
  );
}

/** 섹션 제목(1.0625rem) + 선택적 한 줄 설명 */
export function SectionTitle({ id, title, description, children }: {
  id?: string; title: string; description?: ReactNode; children?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-0.5">
      <h3 id={id} className="text-[1.0625rem] font-semibold leading-snug">
        {title}
        {children}
      </h3>
      {description && <p className="text-[0.8125rem] text-[var(--text-secondary)]">{description}</p>}
    </div>
  );
}
