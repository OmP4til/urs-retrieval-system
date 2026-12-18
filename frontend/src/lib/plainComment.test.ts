import { describe, expect, it } from 'vitest'

import { plainComment } from './plainComment'

describe('plainComment', () => {
  it('drops the author and keeps the words', () => {
    expect(plainComment('[Khatib, Mohammed] Complied with.')).toBe('Complied with.')
  })

  it('puts each comment on its own line', () => {
    expect(plainComment('[A] First. | [B] Second.')).toBe('First.\nSecond.')
  })

  it('drops the "more" marker', () => {
    expect(plainComment('[A] First. | [B] Second. ... (+2 more)')).toBe('First.\nSecond.')
  })

  it('leaves text that has no author alone, brackets inside included', () => {
    expect(plainComment('Use SS 316L [see annexure] for all parts.')).toBe(
      'Use SS 316L [see annexure] for all parts.',
    )
  })

  it('gives nothing for nothing', () => {
    expect(plainComment('')).toBe('')
  })
})
