import { Card, ErrorBanner, Metric, Notice, Skeleton } from '@/components/ui'

import styles from './MasterDatabaseCard.module.css'
import { useMasterDatabase } from './useMasterDatabase'

/** The curated workbook of agreed responses: how big it is, and that matching checks it first. */
export function MasterDatabaseCard() {
  const master = useMasterDatabase()

  return (
    <Card title="Master database">
      <p className={styles.lead}>
        The workbook of agreed responses. A new document is checked against it first, and only what
        it does not answer is searched for in the documents below.
      </p>

      {master.isPending ? <Skeleton label="Loading the master database" rows={1} /> : null}

      {master.isError ? (
        <ErrorBanner title="Could not load the master database">{master.error.message}</ErrorBanner>
      ) : null}

      {master.isSuccess && !master.data.available ? (
        <Notice tone="warning">
          The master database workbook was not found or could not be read, so matching skips this
          check and uses only the documents below.
        </Notice>
      ) : null}

      {master.isSuccess && master.data.available ? (
        <div className={styles.metrics}>
          <Metric label="Total requirements" value={master.data.total_requirements} />
          <Metric label="With responses" value={master.data.requirements_with_responses} />
          <Metric label="Without responses" value={master.data.requirements_without_responses} />
        </div>
      ) : null}
    </Card>
  )
}
