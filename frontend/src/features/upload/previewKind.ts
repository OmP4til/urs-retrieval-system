/** What can be shown of a chosen file before it is uploaded. */
export type PreviewKind = 'pdf' | 'docx' | 'doc' | 'other'

/**
 * Rendering a Word file happens in the browser's memory, so a very large one would freeze the
 * tab. Past this size the file is still uploaded as normal; it just is not drawn.
 */
export const MAX_DOCX_PREVIEW_BYTES = 25 * 1024 * 1024

export function previewKind(fileName: string): PreviewKind {
  const name = fileName.toLowerCase()
  if (name.endsWith('.pdf')) return 'pdf'
  if (name.endsWith('.docx')) return 'docx'
  if (name.endsWith('.doc')) return 'doc'
  return 'other'
}
