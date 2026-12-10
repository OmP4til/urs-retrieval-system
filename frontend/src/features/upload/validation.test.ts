import { describe, expect, it } from 'vitest'

import { MAX_UPLOAD_BYTES, formatBytes, validateFile } from './validation'

function fileOf(name: string, size = 10): File {
  return new File([new Uint8Array(size)], name)
}

describe('validateFile', () => {
  it('accepts Word and PDF files, whatever the case', () => {
    expect(validateFile(fileOf('Spec.docx'))).toBeNull()
    expect(validateFile(fileOf('SPEC.DOC'))).toBeNull()
    expect(validateFile(fileOf('scan.Pdf'))).toBeNull()
  })

  it('explains why Excel is refused', () => {
    expect(validateFile(fileOf('sheet.xlsx'))).toMatch(/Excel files are not supported/)
    expect(validateFile(fileOf('sheet.xls'))).toMatch(/Excel files are not supported/)
  })

  it('refuses other types and files with no extension', () => {
    expect(validateFile(fileOf('notes.txt'))).toMatch(/Unsupported file type/)
    expect(validateFile(fileOf('README'))).toMatch(/Unsupported file type/)
  })

  it('refuses an empty file', () => {
    expect(validateFile(fileOf('a.docx', 0))).toBe('The file is empty.')
  })

  it('refuses a file over the limit, and says by how much it is over', () => {
    const big = new File([], 'big.docx')
    Object.defineProperty(big, 'size', { value: MAX_UPLOAD_BYTES + 1 })
    expect(validateFile(big)).toMatch(/200\.0 MB/)
  })

  it('accepts a file exactly at the limit', () => {
    const edge = new File([], 'edge.docx')
    Object.defineProperty(edge, 'size', { value: MAX_UPLOAD_BYTES })
    expect(validateFile(edge)).toBeNull()
  })
})

describe('formatBytes', () => {
  it('uses the largest sensible unit', () => {
    expect(formatBytes(512)).toBe('512 B')
    expect(formatBytes(2048)).toBe('2 KB')
    expect(formatBytes(955495)).toBe('933 KB')
    expect(formatBytes(5 * 1024 * 1024)).toBe('5.0 MB')
  })
})
