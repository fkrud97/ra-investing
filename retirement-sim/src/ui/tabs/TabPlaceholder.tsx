export function TabPlaceholder({ title }: { title: string }) {
  return (
    <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-6">
      <h2 className="text-lg font-semibold">{title}</h2>
      <p className="mt-2 text-sm text-[var(--text-secondary)]">준비 중입니다.</p>
    </section>
  );
}
