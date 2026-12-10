import { describe, expect, it } from 'vitest'

import { sortBySimilarity } from './sort'

describe('sortBySimilarity', () => {
  it('puts the strongest match first', () => {
    const rows = [{ similarity: 0.61 }, { similarity: 0.98 }, { similarity: 0.7 }]
    expect(sortBySimilarity(rows).map((r) => r.similarity)).toEqual([0.98, 0.7, 0.61])
  })

  it('does not change its input', () => {
    const rows = [{ similarity: 0.1 }, { similarity: 0.9 }]
    sortBySimilarity(rows)
    expect(rows.map((r) => r.similarity)).toEqual([0.1, 0.9])
  })

  it('keeps the original order among equal scores', () => {
    const rows = [
      { similarity: 0.5, id: 'a' },
      { similarity: 0.5, id: 'b' },
      { similarity: 0.5, id: 'c' },
    ]
    expect(sortBySimilarity(rows).map((r) => r.id)).toEqual(['a', 'b', 'c'])
  })
})
