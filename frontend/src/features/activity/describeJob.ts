import type { JobListItem } from '@/api'

/** The newest finished match of a document, or undefined if it has none. `jobs` is newest first. */
export function latestMatch(
  jobs: readonly JobListItem[],
  documentId: number,
): JobListItem | undefined {
  return jobs.find(
    (job) =>
      job.task === 'match_document' && job.document_id === documentId && job.status === 'succeeded',
  )
}

/** What a job did, in a few words. */
export function jobKind(job: JobListItem): string {
  if (job.task === 'match_document') return 'Match'
  switch (job.mode) {
    case 'store':
      return 'Upload and store'
    case 'comments':
      return 'Read comments'
    case 'match':
    case null:
      return 'Upload and match'
  }
}

/** The document a job was about: an upload knows its file name, a match only the document's id. */
export function jobDocumentName(job: JobListItem, names: ReadonlyMap<number, string>): string {
  if (job.document_name) return job.document_name
  if (job.document_id === null) return 'A document'
  return names.get(job.document_id) ?? `Document #${job.document_id}`
}
