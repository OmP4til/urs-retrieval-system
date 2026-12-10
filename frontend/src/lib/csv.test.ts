import { describe, expect, it } from 'vitest'

import { escapeCsvCell, toCsv } from './csv'

describe('escapeCsvCell', () => {
  it('leaves plain text alone', () => {
    expect(escapeCsvCell('inlet air temperature')).toBe('inlet air temperature')
  })

  it('quotes cells containing commas, quotes or line breaks, doubling inner quotes', () => {
    expect(escapeCsvCell('a, b')).toBe('"a, b"')
    expect(escapeCsvCell('say "hi"')).toBe('"say ""hi"""')
    expect(escapeCsvCell('two\nlines')).toBe('"two\nlines"')
    expect(escapeCsvCell('two\r\nlines')).toBe('"two\r\nlines"')
  })

  it('neutralises anything a spreadsheet would run as a formula', () => {
    expect(escapeCsvCell('=SUM(A1:A9)')).toBe("'=SUM(A1:A9)")
    expect(escapeCsvCell('-20 C to 80 C')).toBe("'-20 C to 80 C")
    expect(escapeCsvCell('+1 spare')).toBe("'+1 spare")
    expect(escapeCsvCell('@cmd')).toBe("'@cmd")
  })

  it('still quotes a neutralised cell that needs it', () => {
    expect(escapeCsvCell('=A1,B1')).toBe(`"'=A1,B1"`)
  })

  it('does not touch a trigger character that is not first', () => {
    expect(escapeCsvCell('range 2-4 bar')).toBe('range 2-4 bar')
  })

  it('handles the empty string', () => {
    expect(escapeCsvCell('')).toBe('')
  })
})

describe('toCsv', () => {
  it('writes a header and rows with CRLF line endings and no trailing break', () => {
    expect(
      toCsv(
        ['Requirement', 'Score'],
        [
          ['one', '0.91'],
          ['two, with comma', '0.60'],
        ],
      ),
    ).toBe('Requirement,Score\r\none,0.91\r\n"two, with comma",0.60')
  })

  it('writes just the header when there are no rows', () => {
    expect(toCsv(['A', 'B'], [])).toBe('A,B')
  })
})
