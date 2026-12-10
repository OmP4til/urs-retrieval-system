import { formatSimilarity } from '@/lib/format'

import styles from './SimilarityBar.module.css'

/** A score from 0 to 1 as a number and a bar. The number is the information; the bar is for scanning. */
export function SimilarityBar({ value }: { value: number }) {
  const percent = Math.max(0, Math.min(1, value)) * 100
  return (
    <span className={styles.wrap}>
      <span className={styles.number}>{formatSimilarity(value)}</span>
      <span className={styles.track} aria-hidden="true">
        <span className={styles.fill} style={{ width: `${percent}%` }} />
      </span>
    </span>
  )
}
