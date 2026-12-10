/** Rows strongest match first. Returns a new array; the input is untouched. */
export function sortBySimilarity<T extends { similarity: number }>(rows: readonly T[]): T[] {
  return [...rows].sort((a, b) => b.similarity - a.similarity)
}
