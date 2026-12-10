import { cx } from '@/lib/cx'

import styles from './ProgressBar.module.css'

interface ProgressBarProps {
  value: number
  /** Zero or less means the total is not known yet: the bar shows as indeterminate. */
  max: number
  /** What is progressing, for screen readers: "Matching requirements". */
  label: string
}

export function ProgressBar({ value, max, label }: ProgressBarProps) {
  const known = max > 0
  const percent = known ? Math.min(100, Math.round((value / max) * 100)) : 0

  return (
    <div
      className={styles.track}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={known ? max : undefined}
      aria-valuenow={known ? value : undefined}
    >
      <div
        className={cx(styles.bar, !known && styles.indeterminate)}
        style={known ? { width: `${percent}%` } : undefined}
      />
    </div>
  )
}
