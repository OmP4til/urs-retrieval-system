import { cx } from '@/lib/cx'

import styles from './Metric.module.css'

type Accent = 'neutral' | 'red' | 'green' | 'blue'

interface MetricProps {
  label: string
  value: number | string
  accent?: Accent
  /** One line of explanation shown under the value. */
  hint?: string
}

/** A figure with a label. The coloured edge means something, so it is optional. */
export function Metric({ label, value, accent = 'neutral', hint }: MetricProps) {
  return (
    <div className={cx(styles.metric, styles[accent])}>
      <div className={styles.label}>{label}</div>
      <div className={styles.value}>
        {typeof value === 'number' ? value.toLocaleString('en-US') : value}
      </div>
      {hint ? <div className={styles.hint}>{hint}</div> : null}
    </div>
  )
}
