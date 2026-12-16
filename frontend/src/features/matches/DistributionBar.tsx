import { cx } from '@/lib/cx'

import styles from './DistributionBar.module.css'
import { TABLE_ORDER, TABLES, type TableId } from './tableSpecs'

/** How the requirements divide between the three lists. The legend says the same in words. */
export function DistributionBar({ counts }: { counts: Record<TableId, number> }) {
  const total = TABLE_ORDER.reduce((sum, id) => sum + counts[id], 0)
  if (total === 0) return null
  const share = (id: TableId) => (counts[id] / total) * 100
  return (
    <div className={styles.wrap}>
      <div className={styles.bar} aria-hidden="true">
        {TABLE_ORDER.map((id) => (
          <span
            key={id}
            className={cx(styles.part, styles[TABLES[id].accent])}
            style={{ width: `${share(id)}%` }}
          />
        ))}
      </div>
      <ul className={styles.legend}>
        {TABLE_ORDER.map((id) => (
          <li key={id} className={styles[TABLES[id].accent]}>
            <span className={styles.dot} aria-hidden="true" />
            {TABLES[id].title}: {Math.round(share(id))}%
          </li>
        ))}
      </ul>
    </div>
  )
}
