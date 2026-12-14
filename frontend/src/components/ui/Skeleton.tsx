import styles from './Skeleton.module.css'

interface SkeletonProps {
  /** What is loading, announced to screen readers: <Skeleton label="Loading documents" /> */
  label: string
  /** How many placeholder rows to draw; roughly how many the real content will have. */
  rows?: number
}

/**
 * A grey outline of the content that is on its way. It takes about the room the content will,
 * so the page does not jump when the data arrives, which a lone spinner does not.
 */
export function Skeleton({ label, rows = 3 }: SkeletonProps) {
  return (
    <div role="status">
      <span className="visually-hidden">{label}…</span>
      <div aria-hidden="true" className={styles.rows}>
        {Array.from({ length: rows }, (_, index) => (
          <div key={index} className={styles.row}>
            <span className={styles.bar} />
            <span className={styles.bar} />
            <span className={styles.bar} />
          </div>
        ))}
      </div>
    </div>
  )
}
