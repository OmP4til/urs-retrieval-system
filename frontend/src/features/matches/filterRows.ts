/**
 * Searching the result tables. Pure, so it is tested without a screen.
 *
 * A row keeps the position it has in its full table (`index`), because that position is part of
 * the row's React key: filtering must not make a row look like a different row, or a reviewer
 * who is typing a response loses it the moment the search changes.
 */
import type { MatchRow } from '@/api'

import type { TableSpec } from './tableSpecs'

export interface IndexedRow {
  row: MatchRow
  /** Where the row sits in its table before any search. */
  index: number
}

export function indexRows(rows: readonly MatchRow[]): IndexedRow[] {
  return rows.map((row, index) => ({ row, index }))
}

/** The words to look for: lower case, split on spaces, empty when the box is blank. */
export function searchTerms(query: string): string[] {
  return query.toLowerCase().split(/\s+/).filter(Boolean)
}

/**
 * The rows that contain every word of the query in what the table shows for them: the text of
 * each of its columns, and the response a reviewer saved in place of the starting one. Only
 * what is on screen counts. The No Match table shows no match columns on purpose, so a rejected
 * candidate hiding in the data must not make a row look like a hit for no visible reason.
 * With a blank query, all rows (the same array).
 */
export function filterRows(
  entries: readonly IndexedRow[],
  spec: TableSpec,
  query: string,
  savedText: (row: MatchRow) => string | undefined,
): readonly IndexedRow[] {
  const terms = searchTerms(query)
  if (terms.length === 0) return entries
  return entries.filter(({ row }) => {
    const haystack = spec.columns
      .map((column) =>
        column.kind === 'response' ? (savedText(row) ?? column.text(row)) : column.text(row),
      )
      .join('\n')
      .toLowerCase()
    return terms.every((term) => haystack.includes(term))
  })
}
