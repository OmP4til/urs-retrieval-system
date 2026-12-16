/**
 * What each of the three result tables shows. One definition drives both the table
 * on screen and the CSV download, so they can never disagree about columns.
 */
import type { MatchRow } from '@/api'
import { formatSimilarity } from '@/lib/format'

export type TableId = 'deviation' | 'historical' | 'no_match'
export type Accent = 'red' | 'green' | 'blue'

/**
 * text        plain cell
 * similarity  the score, drawn as a bar
 * response    something the reviewer types
 */
export type ColumnKind = 'text' | 'similarity' | 'response'

export interface Column {
  id: string
  header: string
  kind: ColumnKind
  /** Wide columns hold sentences; narrow ones hold a word or a number. */
  wide?: boolean
  /** A single word that must not break across lines ("functional", not "function / al"). */
  compact?: boolean
  /** The cell's text. For a `response` column this is the starting value. */
  text: (row: MatchRow) => string
}

export interface TableSpec {
  id: TableId
  number: 1 | 2 | 3
  title: string
  subtitle: string
  accent: Accent
  emptyMessage: string
  /** Start of the CSV file name; the document's name is appended. */
  fileStem: string
  /** Whether rows carry a match a reviewer can mark correct or wrong. */
  judge: boolean
  columns: readonly Column[]
}

const requirement: Column = {
  id: 'requirement',
  header: 'URS Requirement',
  kind: 'text',
  wide: true,
  text: (r) => r.requirement,
}
const matched: Column = {
  id: 'matched',
  header: 'Matched Requirement',
  kind: 'text',
  wide: true,
  text: (r) => r.matched_requirement,
}
const similarity: Column = {
  id: 'similarity',
  header: 'Similarity',
  kind: 'similarity',
  text: (r) => formatSimilarity(r.similarity),
}
const category: Column = {
  id: 'category',
  header: 'Category',
  kind: 'text',
  compact: true,
  text: (r) => r.category,
}
const priority: Column = {
  id: 'priority',
  header: 'Priority',
  kind: 'text',
  compact: true,
  text: (r) => r.priority,
}
const source: Column = {
  id: 'source',
  header: 'Match Source',
  kind: 'text',
  text: (r) => r.match_source,
}

export const TABLES: Record<TableId, TableSpec> = {
  deviation: {
    id: 'deviation',
    number: 1,
    title: 'Deviation List',
    subtitle: 'Matched against the Master Database',
    accent: 'red',
    emptyMessage: 'No requirement matched the Master Database.',
    fileStem: 'deviation_list',
    judge: true,
    columns: [
      requirement,
      matched,
      // The master database already holds an agreed response; it is the starting point.
      {
        id: 'response',
        header: 'Deviations / Response',
        kind: 'response',
        wide: true,
        text: (r) => r.comments,
      },
      similarity,
      category,
      priority,
      source,
    ],
  },
  historical: {
    id: 'historical',
    number: 2,
    title: 'Historical Matches',
    subtitle: 'Matched against previously processed documents',
    accent: 'green',
    emptyMessage: 'No requirement matched a previously processed document.',
    fileStem: 'historical_matches',
    judge: true,
    columns: [
      requirement,
      matched,
      {
        id: 'history',
        header: 'Historical Comments & Responses',
        kind: 'text',
        wide: true,
        text: (r) => r.comments,
      },
      // For the download; on screen it is a tag beside the source.
      {
        id: 'customer',
        header: 'Matched Customer',
        kind: 'text',
        text: (r) => r.match_customer ?? '',
      },
      similarity,
      {
        id: 'response',
        header: 'Deviations / Response',
        kind: 'response',
        wide: true,
        text: () => '',
      },
      category,
      priority,
      source,
    ],
  },
  no_match: {
    id: 'no_match',
    number: 3,
    title: 'No Match',
    subtitle: 'No usable match - a response needs writing from scratch',
    accent: 'blue',
    emptyMessage: 'Every requirement has a match.',
    fileStem: 'no_match_list',
    judge: false,
    // Deliberately no match columns: a rejected candidate would invite being read as a match.
    columns: [
      requirement,
      {
        id: 'response',
        header: 'Deviations / Response (manual input required)',
        kind: 'response',
        wide: true,
        text: () => '',
      },
      category,
      priority,
    ],
  },
}

/** The column the verdict buttons sit beside: the match they pass judgement on. */
export const VERDICT_AFTER = 'matched'

/** The id of a list's panel, so its tab and the panel agree. */
export function tableAnchor(id: TableId): string {
  return `table-${id}`
}

/** The id of a list's tab, which names its panel. */
export function tabId(id: TableId): string {
  return `tab-${id}`
}

export const TABLE_ORDER: readonly TableId[] = ['deviation', 'historical', 'no_match']

export function responseColumn(spec: TableSpec): Column | undefined {
  return spec.columns.find((column) => column.kind === 'response')
}
