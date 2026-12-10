/**
 * Checks a file before it is sent. They exist to save the user a wait; the server
 * checks again and is the authority (it also looks inside the file).
 */

export const ACCEPTED_EXTENSIONS = ['.docx', '.doc', '.pdf'] as const

/** Matches the server's default MAX_UPLOAD_MB. A server set lower still refuses with its own message. */
export const MAX_UPLOAD_BYTES = 200 * 1024 * 1024

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

/** A user-facing problem with the file, or null if it looks fine. */
export function validateFile(file: File): string | null {
  const name = file.name.toLowerCase()
  const dot = name.lastIndexOf('.')
  const extension = dot === -1 ? '' : name.slice(dot)

  if (extension === '.xlsx' || extension === '.xls') {
    return 'Excel files are not supported. Upload a Word document (.docx, .doc) or a PDF.'
  }
  if (!(ACCEPTED_EXTENSIONS as readonly string[]).includes(extension)) {
    return `Unsupported file type. Upload one of: ${ACCEPTED_EXTENSIONS.join(', ')}.`
  }
  if (file.size === 0) return 'The file is empty.'
  if (file.size > MAX_UPLOAD_BYTES) {
    return `The file is ${formatBytes(file.size)}; the limit is ${formatBytes(MAX_UPLOAD_BYTES)}.`
  }
  return null
}
