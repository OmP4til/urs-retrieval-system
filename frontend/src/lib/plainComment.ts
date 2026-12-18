/**
 * A previous comment as the results table shows it is "[Author] text | [Author] text ... (+2 more)".
 * As a response to reuse it should be the words only: no names, no separators, no "more".
 */
export function plainComment(inline: string): string {
  return inline
    .replace(/\s*\.\.\. \(\+\d+ more\)\s*$/, '')
    .split(' | ')
    .map((part) => part.replace(/^\[[^\]]*\]\s*/, '').trim())
    .filter((part) => part !== '')
    .join('\n')
}
