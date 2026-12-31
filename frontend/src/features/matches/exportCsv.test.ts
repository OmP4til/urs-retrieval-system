import { describe, expect, it } from 'vitest'

import type { MatchRow } from '@/api'
import { makeMatchResult, makeRow } from '@/test/fixtures'

import { allResultsCsv, cellValues, csvFileName, tableCsv } from './exportCsv'
import { responseColumn, TABLE_ORDER, TABLES } from './tableSpecs'

const none = () => undefined

describe('table definitions', () => {
  it('number the tables 1 to 3 in display order', () => {
    expect(TABLE_ORDER.map((id) => TABLES[id].number)).toEqual([1, 2, 3])
  })

  it('give every table exactly one response column', () => {
    for (const id of TABLE_ORDER) {
      expect(TABLES[id].columns.filter((c) => c.kind === 'response')).toHaveLength(1)
    }
  })

  it('show no match columns in the No Match table, so a rejected candidate is never mistaken for a match', () => {
    const headers = TABLES.no_match.columns.map((c) => c.header)
    expect(headers).toEqual([
      'URS Requirement',
      'Deviations / Response (manual input required)',
      'Category',
      'Priority',
    ])
  })

  it('start the Deviation List response from the master database answer', () => {
    const row = makeMatchResult().deviation[0]!
    expect(responseColumn(TABLES.deviation)?.text(row)).toBe('Agreed: supplied as standard.')
  })

  it('start the other responses empty', () => {
    const row = makeMatchResult().historical[0]!
    expect(responseColumn(TABLES.historical)?.text(row)).toBe('')
    expect(responseColumn(TABLES.no_match)?.text(row)).toBe('')
  })
})

describe('cellValues', () => {
  it('uses the default response until the reviewer types one', () => {
    const row = makeMatchResult().deviation[0]!
    const base = cellValues(TABLES.deviation, row, none)
    expect(base[2]).toBe('Agreed: supplied as standard.')

    const edited = cellValues(TABLES.deviation, row, (r) =>
      r === row ? 'Our own wording' : undefined,
    )
    expect(edited[2]).toBe('Our own wording')
  })

  it('treats a response the reviewer cleared as empty, not as the default', () => {
    const row = makeMatchResult().deviation[0]!
    const cleared = cellValues(TABLES.deviation, row, () => '')
    expect(cleared[2]).toBe('')
  })
})

describe('tableCsv', () => {
  it('writes the same columns as the table, then one row per requirement', () => {
    const rows = makeMatchResult().no_match
    const csv = tableCsv(TABLES.no_match, rows, none).split('\r\n')
    expect(csv[0]).toBe(
      'URS Requirement,Deviations / Response (manual input required),Category,Priority',
    )
    expect(csv).toHaveLength(1 + rows.length)
  })

  it('includes what the reviewer typed', () => {
    const rows = makeMatchResult().no_match
    const typed = (row: MatchRow) => (row === rows[1] ? 'We will supply X' : undefined)
    expect(tableCsv(TABLES.no_match, rows, typed)).toContain(
      'Second unmatched requirement.,We will supply X,',
    )
  })

  it('stops a requirement that starts with a minus sign being run as a formula', () => {
    const csv = tableCsv(TABLES.no_match, makeMatchResult().no_match, none)
    expect(csv).toContain("'-20 C storage shall be possible.")
  })

  it('quotes text containing commas', () => {
    const row = makeRow({ requirement: 'Provide a, b and c.' })
    expect(tableCsv(TABLES.no_match, [row], none)).toContain('"Provide a, b and c."')
  })
})

describe('texts read from a picture', () => {
  const picture = { document_id: 1, keys: ['k'], read: true }
  const rows = [
    makeRow({ requirement: 'Tank', requirement_picture: picture, comment_picture: picture }),
    makeRow({ requirement: 'Pump', requirement_picture: { ...picture, read: false } }),
  ]

  it('are named in a last column, which only appears when there are any', () => {
    const lines = tableCsv(TABLES.no_match, rows, none).split('\r\n')
    expect(lines[0]).toMatch(/,Read From Picture$/)
    expect(lines[1]).toMatch(/,"URS requirement, comment"$/)
    expect(lines[2]).toMatch(/,$/)
    expect(tableCsv(TABLES.no_match, rows.slice(1), none)).not.toContain('Read From Picture')
  })

  it('are named in the file with all results too', () => {
    const result = { ...makeMatchResult(), no_match: rows }
    expect(allResultsCsv(result, none)).toContain('"URS requirement, comment"')
  })
})

describe('allResultsCsv', () => {
  const lines = (lookup = none) => allResultsCsv(makeMatchResult(), lookup).split('\r\n')

  it('has one row per requirement plus a header, each labelled with its table', () => {
    const all = lines()
    expect(all[0]).toBe(
      'URS Requirement,Matched Requirement,Historical Comments,Deviations,Similarity,Category,Priority,Match Source,Table',
    )
    expect(all).toHaveLength(1 + 6)
    expect(all.slice(1).map((l) => l.split(',').at(-1))).toEqual([
      'Deviation List',
      'Historical Matches',
      'Historical Matches',
      'Historical Matches',
      'No Match',
      'No Match',
    ])
  })

  it('orders each table strongest match first', () => {
    const all = lines()
    const historical = all
      .filter((l) => l.endsWith('Historical Matches'))
      .map((l) => l.split(',')[0])
    expect(historical).toEqual([
      'Strong historical one.',
      'Middle historical one.',
      'Weak historical one.',
    ])
  })

  it('puts the master response in the Deviations column, and history in its own column', () => {
    const all = lines()
    expect(all[1]).toContain('Agreed: supplied as standard.')
    expect(all[2]).toContain('[Asha] We comply')
  })

  it('leaves match columns empty for an unmatched requirement', () => {
    const noMatch = lines().filter((l) => l.endsWith('No Match'))[1]!
    expect(noMatch.split(',').slice(1, 3)).toEqual(['', ''])
  })

  it('includes typed responses', () => {
    const result = makeMatchResult()
    const csv = allResultsCsv(result, (r) =>
      r === result.historical[1] ? 'Per clause 4.2' : undefined,
    )
    expect(csv).toContain('Per clause 4.2')
  })
})

describe('csvFileName', () => {
  it('joins a stem and the document name without its extension', () => {
    expect(csvFileName('deviation_list', 'GLATT copy.docx')).toBe('deviation_list_GLATT copy.csv')
  })
})
