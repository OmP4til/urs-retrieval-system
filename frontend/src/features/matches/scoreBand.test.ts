import { describe, expect, it } from 'vitest'

import { scoreBand } from './scoreBand'

describe('scoreBand', () => {
  it('names the three bands at their edges', () => {
    expect(scoreBand(1).label).toBe('Good match')
    expect(scoreBand(0.85).label).toBe('Good match')
    expect(scoreBand(0.849).label).toBe('Likely match')
    expect(scoreBand(0.7).label).toBe('Likely match')
    expect(scoreBand(0.699).label).toBe('Please check')
    expect(scoreBand(0).label).toBe('Please check')
  })
})
