/** Offer text to the user as a file download. Browser-only; the text itself is built elsewhere. */
export function downloadTextFile(filename: string, content: string, mimeType: string): void {
  const url = URL.createObjectURL(new Blob([content], { type: mimeType }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.append(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

/** Excel reads a CSV as the local code page unless it starts with a byte order mark. */
const UTF8_BOM = '﻿'

export function downloadCsv(filename: string, csv: string): void {
  downloadTextFile(filename, UTF8_BOM + csv, 'text/csv;charset=utf-8')
}
