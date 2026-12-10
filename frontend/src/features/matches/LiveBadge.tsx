import type { LiveStatus } from '@/api'
import { cx } from '@/lib/cx'

import styles from './LiveBadge.module.css'

const TEXT: Record<LiveStatus, string> = {
  connecting: 'Connecting…',
  live: 'Live: changes by others appear here as they are saved',
  reconnecting: 'Reconnecting: changes by others may be missing until it is back',
}

/** Whether this page is receiving other people's saves as they happen. */
export function LiveBadge({ status }: { status: LiveStatus }) {
  return (
    <span className={styles.badge} role="status">
      <span className={cx(styles.dot, styles[status])} aria-hidden="true" />
      {TEXT[status]}
    </span>
  )
}
