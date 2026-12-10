/**
 * CSV writing (RFC 4180). Pure: it returns a string; saving it is `download.ts`.
 */

/**
 * Spreadsheets treat a cell that starts with one of these as a formula, so a
 * requirement beginning "-20 C to ..." or "=..." would be evaluated rather than
 * shown. A leading apostrophe makes the cell plain text.
 */
const FORMULA_TRIGGERS = ['=', '+', '-', '@', '\t', '\r']

/** Text safe to put in a cell: formula-neutralised, then quoted if it needs to be. */
export function escapeCsvCell(value: string): string {
  const first = value.charAt(0)
  const text = FORMULA_TRIGGERS.includes(first) ? `'${value}` : value
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

/** A header row and data rows as CSV text, with CRLF line endings. */
export function toCsv(header: readonly string[], rows: readonly (readonly string[])[]): string {
  return [header, ...rows].map((row) => row.map(escapeCsvCell).join(',')).join('\r\n')
}
