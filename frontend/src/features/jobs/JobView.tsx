import { Link, useNavigate } from 'react-router-dom'

import { ApiError, isCommentsResult, isIngestResult, isMatchResult, type JobResult } from '@/api'
import { Button, ErrorBanner, Spinner, StatusPill } from '@/components/ui'
import { MatchResults } from '@/features/matches'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'

import { CommentsView } from './CommentsView'
import { IngestSummary } from './IngestSummary'
import { JobProgress } from './JobProgress'
import styles from './JobView.module.css'
import { jobTitle } from './stages'
import { useJob } from './useJob'
import { useJobResult } from './useJobResult'

function ResultView({ result }: { result: JobResult }) {
  const navigate = useNavigate()
  if (isMatchResult(result)) {
    return (
      <MatchResults result={result} onMatchAgain={(jobId) => void navigate(`/jobs/${jobId}`)} />
    )
  }
  if (isCommentsResult(result)) return <CommentsView result={result} />
  if (isIngestResult(result)) {
    return (
      <>
        <IngestSummary result={result} />
        {/* Match mode: the upload queued a match job. Follow it right here. */}
        {result.match_job_id === undefined ? null : (
          <div className={styles.followOn}>
            <JobView jobId={result.match_job_id} embedded />
          </div>
        )}
      </>
    )
  }
  return null
}

interface JobViewProps {
  jobId: number
  /** Shown inside another job's page: a smaller heading, and no page title of its own. */
  embedded?: boolean
}

/** One job, start to finish: its status, live progress, and (when done) its result. */
export function JobView({ jobId, embedded = false }: JobViewProps) {
  const job = useJob(jobId)
  const succeeded = job.data?.status === 'succeeded'
  const result = useJobResult(jobId, succeeded)

  // An embedded view must not fight the page around it for the tab title.
  useDocumentTitle(embedded ? null : job.data ? jobTitle(job.data) : undefined)

  if (job.isPending) return <Spinner label="Loading job" />

  if (job.isError) {
    const notFound = job.error instanceof ApiError && job.error.status === 404
    return (
      <ErrorBanner
        title={notFound ? 'Job not found' : 'Could not load this job'}
        action={
          notFound ? undefined : <Button onClick={() => void job.refetch()}>Try again</Button>
        }
      >
        {notFound
          ? 'There is no job with this number. It may have been removed, or the address is wrong.'
          : job.error.message}
      </ErrorBanner>
    )
  }

  const data = job.data
  const Heading = embedded ? 'h2' : 'h1'

  return (
    <div className={styles.view}>
      <div className={styles.heading}>
        <Heading>{jobTitle(data)}</Heading>
        <StatusPill status={data.status} />
        {!embedded && data.document_id !== null ? (
          <Link to={`/documents/${data.document_id}`}>View this document</Link>
        ) : null}
      </div>

      {data.status === 'queued' || data.status === 'running' ? <JobProgress job={data} /> : null}

      {data.status === 'failed' ? (
        <ErrorBanner title="This job failed">
          {data.error ?? 'No reason was recorded. Check the worker’s log.'}
        </ErrorBanner>
      ) : null}

      {data.status === 'cancelled' ? <ErrorBanner title="This job was cancelled" /> : null}

      {succeeded && result.isPending ? <Spinner label="Loading the result" /> : null}
      {succeeded && result.isError ? (
        <ErrorBanner
          title="The job finished but its result could not be loaded"
          action={<Button onClick={() => void result.refetch()}>Try again</Button>}
        >
          {result.error.message}
        </ErrorBanner>
      ) : null}
      {result.data ? <ResultView result={result.data} /> : null}
    </div>
  )
}
