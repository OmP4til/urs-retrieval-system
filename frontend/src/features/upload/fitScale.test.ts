import { describe, expect, it } from 'vitest'

import { fitScale, lengthToPixels } from './fitScale'

describe('fitScale', () => {
  it('shrinks a page wider than the panel to fit it', () => {
    // A 1123px landscape page with 60px of margin either side, in a 950px panel.
    expect(fitScale(1123, 60, 950)).toBeCloseTo(950 / 1183)
  })

  it('leaves a page that already fits at full size, however wide the panel', () => {
    expect(fitScale(794, 60, 900)).toBe(1)
    expect(fitScale(794, 60, 4000)).toBe(1)
  })

  it('leaves it at full size when nothing can be measured yet', () => {
    expect(fitScale(0, 60, 900)).toBe(1)
    expect(fitScale(794, 60, 0)).toBe(1)
    expect(fitScale(Number.NaN, 60, 900)).toBe(1)
  })
})

describe('lengthToPixels', () => {
  it('reads the points docx-preview writes, not as pixels', () => {
    // A4 portrait is 595.45pt wide: 794px.
    expect(lengthToPixels('595.45pt')).toBeCloseTo(794, 0)
  })

  it('reads the other units a page width might come in', () => {
    expect(lengthToPixels('816px')).toBe(816)
    expect(lengthToPixels('816')).toBe(816)
    expect(lengthToPixels('1in')).toBe(96)
    expect(lengthToPixels('2.54cm')).toBeCloseTo(96)
    expect(lengthToPixels('25.4mm')).toBeCloseTo(96)
  })

  it('gives 0 for anything that is not a plain length, so the page is left at full size', () => {
    for (const value of ['', 'auto', '50%', 'calc(1px + 2px)', '12em', undefined, null]) {
      expect(lengthToPixels(value)).toBe(0)
    }
  })
})
