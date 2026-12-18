import { API_PREFIX, request } from './client'
import type { WordExport, WordExportStyle } from './types'

/** What downloading the document's Word file with the responses written in would do. */
export function getWordExport(documentId: number, style: WordExportStyle): Promise<WordExport> {
  return request<WordExport>(`/documents/${documentId}/word-export?style=${style}`)
}

/** Where the Word file itself is downloaded from: a link, so the browser saves it. */
export function wordExportFileUrl(documentId: number, style: WordExportStyle): string {
  return `${API_PREFIX}/documents/${documentId}/word-export/file?style=${style}`
}
