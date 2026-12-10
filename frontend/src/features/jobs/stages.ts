import type { Job } from '@/api'

const STAGE_LABELS: Record<string, string> = {
  parsing: 'Reading the document',
  structuring: 'Finding the requirements',
  comments: 'Reading the reviewers’ comments',
  storing: 'Saving the requirements',
  master: 'Checking the master database',
  historical: 'Searching previous documents',
}

/** What the job is doing right now, in words. */
export function describeProgress(job: Job): string {
  switch (job.status) {
    case 'queued':
      return 'Waiting for a worker to pick this up'
    case 'running':
      return job.stage ? (STAGE_LABELS[job.stage] ?? job.stage) : 'Starting'
    case 'succeeded':
      return 'Finished'
    case 'failed':
      return 'Failed'
    case 'cancelled':
      return 'Cancelled'
  }
}

/** The page heading for a job. Upload jobs know the file name; match jobs know the document id. */
export function jobTitle(job: Job): string {
  if (job.task === 'process_document') {
    const verb = job.mode === 'comments' ? 'Reading comments in' : 'Processing'
    return `${verb} ${job.document_name ?? 'a document'}`
  }
  if (job.task === 'match_document') {
    return job.document_id === null
      ? 'Matching a document'
      : `Matching document #${job.document_id}`
  }
  return `Job #${job.id}`
}

/** Whether the bar should show a measured fraction (true) or just "working" (false). */
export function hasMeasurableProgress(job: Job): boolean {
  return job.status === 'running' && job.total > 1
}
