export function hostOf(url: string): string {
  try { return new URL(url).hostname.replace(/^www\./, ''); } catch { return url; }
}
/** http(s) 링크만 허용 (javascript: 등 차단). */
export const safeHref = (u: string): string | undefined => (/^https?:\/\//i.test(u) ? u : undefined);
