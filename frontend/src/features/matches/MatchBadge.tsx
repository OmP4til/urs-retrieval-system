import { cx } from '@/lib/cx'
import { formatSimilarity } from '@/lib/format'

import styles from './MatchBadge.module.css'
import { scoreBand } from './scoreBand'

/**
 * How much to trust a match, in words first: "Good match", "Likely match" or "Please check", with
 * the score after it. The colour repeats the words and is never the only signal.
 */
export function MatchBadge({ value }: { value: number }) {
  const band = scoreBand(value)
  return (
    <span className={cx(styles.badge, styles[band.tone])}>
      {band.label}
      <span className={styles.number} title="How alike the two read, from 0 to 1">
        {formatSimilarity(value)}
      </span>
    </span>
  )
}
