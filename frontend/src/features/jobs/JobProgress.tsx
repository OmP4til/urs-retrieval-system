import type { Job } from '@/api'
import { Card, ProgressBar } from '@/components/ui'
import { pluralize } from '@/lib/format'

import styles from './JobProgress.module.css'
import { describeProgress, hasMeasurableProgress } from './stages'

export function JobProgress({ job }: { job: Job }) {
  const measurable = hasMeasurableProgress(job)
  const text = describeProgress(job)

  return (
    <Card>
      {/* aria-live so a screen reader hears each stage as it starts, not every count. */}
      <p className={styles.stage} aria-live="polite">
        {text}
        {measurable
          ? ` — ${pluralize(job.done, 'requirement')} of ${job.total.toLocaleString('en-US')}`
          : '…'}
      </p>
      <ProgressBar
        value={measurable ? job.done : 0}
        max={measurable ? job.total : 0}
        label={text}
      />
      <p className={styles.hint}>
        You can leave this page. The job keeps running, and this address will show the result.
      </p>
    </Card>
  )
}
