import type { JobStatus } from '@/api'
import { cx } from '@/lib/cx'

import styles from './StatusPill.module.css'

const LABELS: Record<JobStatus, string> = {
  queued: 'Queued',
  running: 'Running',
  succeeded: 'Done',
  failed: 'Failed',
  cancelled: 'Cancelled',
}

export function StatusPill({ status }: { status: JobStatus }) {
  return <span className={cx(styles.pill, styles[status])}>{LABELS[status]}</span>
}
