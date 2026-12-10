import { Link, useParams } from 'react-router-dom'

import { ErrorBanner } from '@/components/ui'

import { JobView } from './JobView'

/** `/jobs/:jobId`. Its own page, so a refresh or a shared link shows the same job. */
export function JobPage() {
  const { jobId } = useParams()
  const id = Number(jobId)

  if (!Number.isInteger(id) || id <= 0) {
    return (
      <ErrorBanner title="That is not a job number" action={<Link to="/">Back to upload</Link>}>
        Job addresses look like /jobs/15.
      </ErrorBanner>
    )
  }

  // key: a different job is a fresh page, with no state carried over from the last one.
  return <JobView key={id} jobId={id} />
}
