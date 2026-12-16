import { cx } from '@/lib/cx'
import { formatSimilarity } from '@/lib/format'

import { scoreBand } from './scoreBand'
import styles from './SimilarityBar.module.css'

/**
 * A score from 0 to 1 as a word, a number and a bar. The word and the number are the information;
 * the bar and its colour are for scanning.
 */
export function SimilarityBar({ value }: { value: number }) {
  const percent = Math.max(0, Math.min(1, value)) * 100
  const band = scoreBand(value)
  return (
    <span
      className={cx(styles.wrap, styles[band.tone])}
      title="How alike the two requirements read"
    >
      <span>{band.label}</span>
      <span className={styles.number}>{formatSimilarity(value)}</span>
      <span className={styles.track} aria-hidden="true">
        <span className={styles.fill} style={{ width: `${percent}%` }} />
      </span>
    </span>
  )
}
