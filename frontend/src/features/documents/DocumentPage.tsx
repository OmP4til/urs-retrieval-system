import { Link, useNavigate, useParams } from 'react-router-dom'

import { ApiError } from '@/api'
import { Button, Card, ErrorBanner, Metric, Spinner } from '@/components/ui'
import { latestMatch, useJobList } from '@/features/activity'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'
import { formatDateTime } from '@/lib/format'

import styles from './DocumentPage.module.css'
import { RequirementList } from './RequirementList'
import { useDocuments } from './useDocuments'
import { useMatchDocument } from './useMatchDocument'

/** `/documents/:documentId` - one stored document: its requirements, and a way to match it. */
export function DocumentPage() {
  const { documentId } = useParams()
  const id = Number(documentId)
  const documents = useDocuments()
  const match = useMatchDocument()
  const navigate = useNavigate()
  const jobs = useJobList()

  const document = documents.data?.find((doc) => doc.id === id)
  useDocumentTitle(document?.name)

  if (documents.isPending) return <Spinner label="Loading document" />
  if (documents.isError) {
    return <ErrorBanner title="Could not load the documents">{documents.error.message}</ErrorBanner>
  }
  if (!document) {
    return (
      <ErrorBanner title="Document not found" action={<Link to="/documents">All documents</Link>}>
        There is no stored document with this number.
      </ErrorBanner>
    )
  }

  const lastMatch = jobs.data ? latestMatch(jobs.data, document.id) : undefined

  const matchError = match.error
    ? match.error instanceof ApiError
      ? match.error.detail
      : 'Could not start matching. Please try again.'
    : null

  return (
    <div className={styles.page}>
      <h1 className={styles.title}>{document.name}</h1>

      <div className={styles.summary}>
        <Metric label="Requirements" value={document.requirement_count} />
        <Card className={styles.action}>
          <div>
            <p>Check this document against the master database and every other document.</p>
            {lastMatch ? (
              <p className={styles.last}>
                Last matched {formatDateTime(lastMatch.created_at)}.{' '}
                <Link to={`/jobs/${lastMatch.id}`}>See that result</Link>
              </p>
            ) : null}
          </div>
          <Button
            variant="primary"
            disabled={match.isPending}
            onClick={() =>
              match.mutate(document.id, {
                onSuccess: (created) => void navigate(`/jobs/${created.job_id}`),
              })
            }
          >
            {match.isPending ? 'Starting…' : 'Match this document'}
          </Button>
        </Card>
      </div>

      {matchError ? <ErrorBanner title="Matching did not start">{matchError}</ErrorBanner> : null}

      <Card title="Requirements and comments">
        <RequirementList documentId={document.id} />
      </Card>
    </div>
  )
}
