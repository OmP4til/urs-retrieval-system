import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'

import { listDocuments, queryKeys } from '@/api'
import {
  Button,
  ButtonLink,
  Card,
  EmptyState,
  ErrorBanner,
  PageHeader,
  Skeleton,
  StatusPill,
} from '@/components/ui'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'
import { formatDateTime, pluralize } from '@/lib/format'

import styles from './ActivityPage.module.css'
import { jobDocumentName, jobKind } from './describeJob'
import { useJobList } from './useJobList'

/** `/activity` - every upload and match, newest first: the way back to an earlier result. */
export function ActivityPage() {
  useDocumentTitle('Recent activity')
  const jobs = useJobList()
  // Only to put a name on a match, which knows its document by number.
  const documents = useQuery({ queryKey: queryKeys.documents, queryFn: listDocuments })
  const names = new Map((documents.data ?? []).map((doc) => [doc.id, doc.name]))

  return (
    <div className={styles.page}>
      <PageHeader
        title="Recent activity"
        subtitle="Everything that has been uploaded or matched. Open one to see its result again."
      />

      {jobs.isPending ? <Skeleton label="Loading recent activity" rows={6} /> : null}

      {jobs.isError ? (
        <ErrorBanner
          title="Could not load the recent activity"
          action={<Button onClick={() => void jobs.refetch()}>Try again</Button>}
        >
          {jobs.error.message}
        </ErrorBanner>
      ) : null}

      {jobs.isSuccess && jobs.data.length === 0 ? (
        <EmptyState title="Nothing has been uploaded or matched yet">
          <Link to="/">Upload a document</Link> to get started.
        </EmptyState>
      ) : null}

      {jobs.isSuccess && jobs.data.length > 0 ? (
        <Card>
          <p className={styles.count} aria-live="polite">
            {pluralize(jobs.data.length, 'recent job')}
          </p>
          <div className={styles.scroll} role="region" aria-label="Recent jobs table" tabIndex={0}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th scope="col">When</th>
                  <th scope="col">What</th>
                  <th scope="col">Document</th>
                  <th scope="col">Status</th>
                  <th scope="col">
                    <span className="visually-hidden">Result</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {jobs.data.map((job) => {
                  const name = jobDocumentName(job, names)
                  return (
                    <tr key={job.id}>
                      <td className={styles.when}>{formatDateTime(job.created_at) || '—'}</td>
                      <td>{jobKind(job)}</td>
                      <td className={styles.name}>{name}</td>
                      <td>
                        <StatusPill status={job.status} />
                      </td>
                      <td className={styles.open}>
                        <ButtonLink
                          to={`/jobs/${job.id}`}
                          variant="ghost"
                          aria-label={`Open ${jobKind(job).toLowerCase()} of ${name}`}
                        >
                          Open
                        </ButtonLink>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>
      ) : null}
    </div>
  )
}
