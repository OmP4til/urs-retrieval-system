import type { MatchResult, MatchRow } from '@/api'
import { baseFileName } from '@/lib/format'
import { toCsv } from '@/lib/csv'
import { sortBySimilarity } from '@/lib/sort'

import { responseColumn, TABLE_ORDER, TABLES, type TableSpec } from './tableSpecs'

/** Looks up what a reviewer saved for a row; undefined means "nothing saved, use the default". */
export type ResponseLookup = (row: MatchRow) => string | undefined

export function cellValues(spec: TableSpec, row: MatchRow, lookup: ResponseLookup): string[] {
  return spec.columns.map((column) =>
    column.kind === 'response' ? (lookup(row) ?? column.text(row)) : column.text(row),
  )
}

const PICTURE_HEADER = 'Read From Picture'

/** Which of a row's texts were read from a picture and need checking; the download has no pictures. */
function readFromPicture(row: MatchRow): string {
  return [
    row.requirement_picture?.read ? 'URS requirement' : '',
    row.matched_picture?.read ? 'matched requirement' : '',
    row.comment_picture?.read ? 'comment' : '',
  ]
    .filter(Boolean)
    .join(', ')
}

/** Adds that as a last column, when any row has something to say in it. */
function withPictureColumn(
  header: string[],
  cells: string[][],
  rows: readonly MatchRow[],
): [string[], string[][]] {
  const notes = rows.map(readFromPicture)
  if (!notes.some(Boolean)) return [header, cells]
  return [[...header, PICTURE_HEADER], cells.map((line, i) => [...line, notes[i] ?? ''])]
}

/** One table as CSV: the same columns, in the same order, as on screen. */
export function tableCsv(
  spec: TableSpec,
  rows: readonly MatchRow[],
  lookup: ResponseLookup,
): string {
  return toCsv(
    ...withPictureColumn(
      spec.columns.map((column) => column.header),
      rows.map((row) => cellValues(spec, row, lookup)),
      rows,
    ),
  )
}

/**
 * All three tables in one file, strongest match first, with a column saying which
 * table each row belongs to.
 */
export function allResultsCsv(result: MatchResult, lookup: ResponseLookup): string {
  const header = [
    'URS Requirement',
    'Matched Requirement',
    'Historical Comments',
    'Deviations',
    'Similarity',
    'Category',
    'Priority',
    'Match Source',
    'Table',
  ]
  const cells: string[][] = []
  const rows: MatchRow[] = []

  for (const tableId of TABLE_ORDER) {
    const spec = TABLES[tableId]
    const response = responseColumn(spec)
    for (const row of sortBySimilarity(result[tableId])) {
      const typed = lookup(row)
      const answer = typed ?? response?.text(row) ?? ''
      rows.push(row)
      cells.push([
        row.requirement,
        tableId === 'no_match' ? '' : row.matched_requirement,
        // In the deviation table the master response is the answer, not "history".
        tableId === 'historical' ? row.comments : '',
        answer,
        tableId === 'no_match' ? '' : row.similarity.toFixed(2),
        row.category,
        row.priority,
        tableId === 'no_match' ? '' : row.match_source,
        spec.title,
      ])
    }
  }
  return toCsv(...withPictureColumn(header, cells, rows))
}

export function csvFileName(stem: string, documentName: string): string {
  return `${stem}_${baseFileName(documentName)}.csv`
}
