import { describe, expect, it } from 'vitest'

import { baseFileName, formatSimilarity, pluralize, truncate } from './format'

describe('formatSimilarity', () => {
  it('shows two decimals', () => {
    expect(formatSimilarity(0.7323205)).toBe('0.73')
    expect(formatSimilarity(1)).toBe('1.00')
    expect(formatSimilarity(0)).toBe('0.00')
  })
})

describe('pluralize', () => {
  it('uses the singular for exactly one', () => {
    expect(pluralize(1, 'requirement')).toBe('1 requirement')
    expect(pluralize(0, 'requirement')).toBe('0 requirements')
    expect(pluralize(331, 'requirement')).toBe('331 requirements')
  })

  it('accepts an irregular plural and groups thousands', () => {
    expect(pluralize(2, 'match', 'matches')).toBe('2 matches')
    expect(pluralize(1234, 'row')).toBe('1,234 rows')
  })
})

describe('truncate', () => {
  it('leaves short text alone and shortens long text with an ellipsis', () => {
    expect(truncate('short', 10)).toBe('short')
    expect(truncate('a long sentence indeed', 10)).toBe('a long se…')
    expect(truncate('a long sentence indeed', 10)).toHaveLength(10)
  })
})

describe('baseFileName', () => {
  it('drops the extension and characters a file name cannot hold', () => {
    expect(baseFileName('URS Coating Machine Rev 1.docx')).toBe('URS Coating Machine Rev 1')
    expect(baseFileName('a:b/c?.pdf')).toBe('a_b_c_')
  })

  it('falls back when nothing usable is left', () => {
    expect(baseFileName('.docx')).toBe('results')
    expect(baseFileName('')).toBe('results')
  })
})
