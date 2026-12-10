import { useHealth } from '@/hooks/useHealth'
import { cx } from '@/lib/cx'

import styles from './HealthIndicator.module.css'

/** A small "is the server up?" light for the header. Text as well as colour. */
export function HealthIndicator() {
  const { data, isPending, isError } = useHealth()

  let tone: 'ok' | 'warn' | 'down' | 'wait' = 'wait'
  let text = 'Checking…'
  let detail = 'Checking the server'

  if (isError) {
    tone = 'down'
    text = 'Offline'
    detail = 'Cannot reach the API'
  } else if (!isPending && data) {
    tone = data.status === 'ok' ? 'ok' : 'warn'
    text = data.status === 'ok' ? 'Online' : 'Degraded'
    detail = `Requirements database ${data.requirements_db ? 'up' : 'DOWN'}, job database ${data.jobs_db ? 'up' : 'DOWN'}`
  }

  return (
    <span className={styles.indicator} title={detail}>
      <span className={cx(styles.dot, styles[tone])} aria-hidden="true" />
      <span>
        <span className="visually-hidden">Server status: </span>
        {text}
      </span>
    </span>
  )
}
