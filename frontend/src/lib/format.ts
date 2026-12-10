/** A similarity as shown to users: two decimals, matching the server's own rounding. */
export function formatSimilarity(similarity: number): string {
  return similarity.toFixed(2)
}

export function pluralize(count: number, singular: string, plural = `${singular}s`): string {
  return `${count.toLocaleString('en-US')} ${count === 1 ? singular : plural}`
}

export function truncate(text: string, maxLength: number): string {
  return text.length <= maxLength ? text : `${text.slice(0, maxLength - 1).trimEnd()}…`
}

/** A file name safe to offer for download: the document's name without its extension. */
export function baseFileName(name: string): string {
  const withoutExtension = name.replace(/\.[^./\\]+$/, '')
  return withoutExtension.replace(/[\\/:*?"<>|]+/g, '_').trim() || 'results'
}

/** A clock time for a saved-at caption, or empty if the timestamp is missing or unreadable. */
export function formatTime(isoTimestamp: string | null): string {
  if (!isoTimestamp) return ''
  const date = new Date(isoTimestamp)
  if (Number.isNaN(date.getTime())) return ''
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

/** A date and clock time for a history entry, or empty if the timestamp is missing or unreadable. */
export function formatDateTime(isoTimestamp: string | null): string {
  if (!isoTimestamp) return ''
  const date = new Date(isoTimestamp)
  if (Number.isNaN(date.getTime())) return ''
  return date.toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}
