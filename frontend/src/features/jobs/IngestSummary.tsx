import type { IngestResult } from '@/api'
import { ButtonLink, Card, Metric } from '@/components/ui'

import styles from './IngestSummary.module.css'

function Breakdown({ title, counts }: { title: string; counts: Record<string, number> }) {
  const entries = Object.entries(counts).sort(([, a], [, b]) => b - a)
  if (entries.length === 0) return null
  return (
    <div>
      <h3 className={styles.breakdownTitle}>{title}</h3>
      <ul className={styles.chips}>
        {entries.map(([name, count]) => (
          <li key={name} className={styles.chip}>
            {name} <strong>{count}</strong>
          </li>
        ))}
      </ul>
    </div>
  )
}

/** What reading an uploaded document produced. */
export function IngestSummary({ result }: { result: IngestResult }) {
  const documentId = result.document.id
  return (
    <Card title="Document read">
      <div className={styles.metrics}>
        <Metric label="Requirements found" value={result.extracted} />
        <Metric label="Newly saved" value={result.added} />
        <Metric
          label="Already stored"
          value={result.skipped}
          hint={result.skipped > 0 ? 'Skipped, not duplicated' : undefined}
        />
        <Metric
          label="With reviewer comments"
          value={result.with_comments}
          hint={`${result.total_comments.toLocaleString('en-US')} comments in total`}
        />
      </div>

      <div className={styles.breakdowns}>
        <Breakdown title="By priority" counts={result.by_priority} />
        <Breakdown title="By category" counts={result.by_category} />
      </div>

      {documentId !== null ? (
        <p className={styles.actions}>
          <ButtonLink to={`/documents/${documentId}`}>View stored requirements</ButtonLink>
        </p>
      ) : null}
    </Card>
  )
}
