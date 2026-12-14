import { useState } from 'react'

import { Button, EmptyState, ErrorBanner, Skeleton } from '@/components/ui'
import { pluralize } from '@/lib/format'

import { RequirementItem } from './RequirementItem'
import styles from './RequirementList.module.css'
import { useRequirements } from './useRequirements'

export function RequirementList({ documentId }: { documentId: number }) {
  const [onlyCommented, setOnlyCommented] = useState(false)
  const query = useRequirements(documentId, onlyCommented)

  const requirements = query.data?.pages.flat() ?? []

  return (
    <div>
      <label className={styles.filter}>
        <input
          type="checkbox"
          checked={onlyCommented}
          onChange={(event) => setOnlyCommented(event.target.checked)}
        />
        Show only requirements with comments
      </label>

      {query.isPending ? <Skeleton label="Loading requirements" rows={6} /> : null}

      {query.isError ? (
        <ErrorBanner
          title="Could not load the requirements"
          action={<Button onClick={() => void query.refetch()}>Try again</Button>}
        >
          {query.error.message}
        </ErrorBanner>
      ) : null}

      {query.isSuccess && requirements.length === 0 ? (
        <EmptyState title={onlyCommented ? 'No requirements with comments' : 'No requirements'} />
      ) : null}

      {requirements.length > 0 ? (
        <>
          <p className={styles.count} aria-live="polite">
            Showing {pluralize(requirements.length, 'requirement')}
            {query.hasNextPage ? ' so far' : ''}
          </p>
          <div>
            {requirements.map((requirement) => (
              <RequirementItem key={requirement.id} requirement={requirement} />
            ))}
          </div>
        </>
      ) : null}

      {query.hasNextPage ? (
        <div className={styles.more}>
          <Button disabled={query.isFetchingNextPage} onClick={() => void query.fetchNextPage()}>
            {query.isFetchingNextPage ? 'Loading…' : 'Show more'}
          </Button>
        </div>
      ) : null}
    </div>
  )
}
