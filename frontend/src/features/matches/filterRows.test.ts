import { describe, expect, it } from 'vitest'

import { makeRow } from '@/test/fixtures'

import { filterRows, indexRows, searchTerms } from './filterRows'
import { TABLES } from './tableSpecs'

const none = () => undefined

const rows = indexRows([
  makeRow({
    requirement: 'The vessel shall be made of 316L stainless steel',
    matched_requirement: 'Vessel material 316L',
    comments: 'Supplied as standard.',
    category: 'functional',
    priority: 'high',
    match_source: 'Master DB (DEV-0177)',
  }),
  makeRow({
    requirement: 'Spray rate measurement by mass flow meter',
    matched_requirement: 'Mass flow meter for spray rate',
    comments: 'Not in scope.',
    category: 'performance',
    priority: 'low',
    match_source: 'Master DB (DEV-0182)',
  }),
])

describe('searchTerms', () => {
  it('splits on any whitespace, lower-cases and drops blanks', () => {
    expect(searchTerms('  Mass   FLOW\tmeter ')).toEqual(['mass', 'flow', 'meter'])
    expect(searchTerms('   ')).toEqual([])
  })
})

describe('filterRows', () => {
  it('returns the very same array for a blank query', () => {
    expect(filterRows(rows, TABLES.deviation, '', none)).toBe(rows)
    expect(filterRows(rows, TABLES.deviation, '   ', none)).toBe(rows)
  })

  it('ignores case', () => {
    expect(filterRows(rows, TABLES.deviation, 'STAINLESS', none)).toHaveLength(1)
  })

  it('needs every word, in any order and in any field', () => {
    expect(filterRows(rows, TABLES.deviation, 'meter mass', none)).toHaveLength(1)
    expect(filterRows(rows, TABLES.deviation, 'meter vessel', none)).toHaveLength(0)
  })

  it('looks at the matched requirement, the comments, the source, the category and the priority', () => {
    expect(filterRows(rows, TABLES.deviation, 'Vessel material', none)).toHaveLength(1)
    expect(filterRows(rows, TABLES.deviation, 'not in scope', none)).toHaveLength(1)
    expect(filterRows(rows, TABLES.deviation, 'DEV-0182', none)).toHaveLength(1)
    expect(filterRows(rows, TABLES.deviation, 'performance', none)).toHaveLength(1)
    expect(filterRows(rows, TABLES.deviation, 'high', none)).toHaveLength(1)
  })

  it('only counts what the table shows', () => {
    // The No Match table has no match columns, so the rejected candidate in these rows is invisible
    // there and must not make them hits.
    expect(filterRows(rows, TABLES.no_match, 'Vessel material', none)).toHaveLength(0)
    expect(filterRows(rows, TABLES.no_match, 'DEV-0182', none)).toHaveLength(0)
    expect(filterRows(rows, TABLES.no_match, 'stainless', none)).toHaveLength(1)
    expect(filterRows(rows, TABLES.no_match, 'performance', none)).toHaveLength(1)
  })

  it('searches the saved response instead of the starting one once somebody has written it', () => {
    const overwritten = (row: { requirement: string }) =>
      row.requirement.startsWith('Spray') ? 'Fitted in the second phase' : undefined
    // "Not in scope" was the starting response of the Spray row; it has been replaced.
    expect(filterRows(rows, TABLES.deviation, 'not in scope', overwritten)).toHaveLength(0)
    expect(filterRows(rows, TABLES.deviation, 'second phase', overwritten)).toHaveLength(1)
  })

  it('looks at the response a reviewer saved', () => {
    const saved = (row: { requirement: string }) =>
      row.requirement.startsWith('Spray') ? 'Fitted in the second phase' : undefined
    const found = filterRows(rows, TABLES.deviation, 'second phase', saved)
    expect(found).toHaveLength(1)
    expect(found[0]?.row.requirement).toMatch(/^Spray/)
  })

  it('keeps each row at its position in the full table', () => {
    const found = filterRows(rows, TABLES.deviation, 'spray', none)
    expect(found.map((entry) => entry.index)).toEqual([1])
  })
})
