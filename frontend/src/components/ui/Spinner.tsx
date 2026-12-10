import styles from './Spinner.module.css'

/** A loading indicator that announces itself: <Spinner label="Loading documents" /> */
export function Spinner({ label }: { label: string }) {
  return (
    <div className={styles.wrap} role="status">
      <span className={styles.spinner} aria-hidden="true" />
      <span>{label}…</span>
    </div>
  )
}
