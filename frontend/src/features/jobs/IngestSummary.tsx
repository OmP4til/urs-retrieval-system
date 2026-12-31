import type { IngestResult } from '@/api'
import { ButtonLink, Card, Metric, Notice } from '@/components/ui'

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
  const leftOut = result.answers_without_wording ?? 0
  const fromPictures = result.read_from_pictures ?? 0
  const unread = result.unread_pictures ?? 0
  const updated = result.updated ?? 0
  const unplaced = result.unplaced_comments ?? []
  return (
    <Card title="Document read">
      <div className={styles.metrics}>
        <Metric label="Requirements found" value={result.extracted} />
        <Metric label="Newly saved" value={result.added} />
        <Metric
          label="Already stored"
          value={result.skipped}
          hint={
            updated > 0
              ? `Not duplicated; comments updated on ${updated}`
              : result.skipped > 0
                ? 'Skipped, not duplicated'
                : undefined
          }
        />
        <Metric
          label="With reviewer comments"
          value={result.with_comments}
          hint={`${result.total_comments.toLocaleString('en-US')} comments in total`}
        />
      </div>

      {leftOut > 0 ? (
        <Notice tone="warning">
          <p>
            {leftOut === 1 ? '1 answer was' : `${leftOut} answers were`} left out: the list gives
            only a clause number, not the wording of the requirement.
          </p>
        </Notice>
      ) : null}
      {fromPictures > 0 ? (
        <Notice tone="warning">
          <p>
            {fromPictures === 1 ? '1 requirement was' : `${fromPictures} requirements were`} read
            from pictures, or have a comment that was. Reading a picture can get letters and signs
            wrong, so check them against the picture shown beside each.
          </p>
        </Notice>
      ) : null}
      {unread > 0 ? (
        <Notice tone="warning">
          <p>
            {unread === 1 ? '1 picture' : `${unread} pictures`} could not be read. If there are
            requirements in {unread === 1 ? 'it' : 'them'}, they are missing here.
          </p>
        </Notice>
      ) : null}

      {unplaced.length > 0 ? (
        <Notice tone="warning">
          <p>
            {unplaced.length === 1 ? '1 comment is' : `${unplaced.length} comments are`} not
            attached to a requirement, because it is not certain which one is meant:
          </p>
          <ul className={styles.unplaced}>
            {unplaced.map(({ on, comment }, index) => (
              <li key={index}>
                {on ? `On “${on}”: ` : null}
                {comment}
              </li>
            ))}
          </ul>
        </Notice>
      ) : null}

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
