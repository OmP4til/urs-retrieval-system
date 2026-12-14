import { describe, expect, it } from 'vitest'

import { previewKind } from './previewKind'

describe('previewKind', () => {
  it('tells the three accepted kinds apart, whatever the case', () => {
    expect(previewKind('URS.pdf')).toBe('pdf')
    expect(previewKind('URS.PDF')).toBe('pdf')
    expect(previewKind('URS.docx')).toBe('docx')
    expect(previewKind('old.DOC')).toBe('doc')
  })

  it('does not take ".doc" for the end of ".docx"', () => {
    expect(previewKind('a.docx')).toBe('docx')
  })

  it('gives up on anything else', () => {
    expect(previewKind('notes.txt')).toBe('other')
    expect(previewKind('pdf')).toBe('other')
  })
})
