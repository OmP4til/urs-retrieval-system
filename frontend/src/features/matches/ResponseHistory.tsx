import { useState } from 'react'

import type { ResponseVersion } from '@/api'
import { Button, ErrorBanner, Spinner } from '@/components/ui'
import { formatDateTime, pluralize } from '@/lib/format'
import { groupVersions } from '@/lib/versionGroups'

import styles from './ResponseHistory.module.css'
import { useResponseHistory } from './useResponseHistory'

interface ResponseHistoryProps {
  documentId: number
  requirementId: number
  /** The version stored now, which is marked "Current" instead of offering a restore. */
  currentVersion: number
  /** False while editing is switched off. */
  canRestore: boolean
  /** Bring a version's text back. The caller saves it as a new version on top. */
  onRestore: (text: string) => void
}

interface Entry {
  key: number
  latest: ResponseVersion
  saves: number
}

/**
 * Every version this response has had, so an answer someone overwrote can be read and
 * brought back. Saves by one person in one sitting are shown as one entry; "Show every
 * save" lists them all.
 */
export function ResponseHistory({
  documentId,
  requirementId,
  currentVersion,
  canRestore,
  onRestore,
}: ResponseHistoryProps) {
  const history = useResponseHistory(documentId, requirementId)
  const [showEverySave, setShowEverySave] = useState(false)

  const entries: Entry[] = (history.data ?? []).length
    ? showEverySave
      ? (history.data ?? []).map((v) => ({ key: v.version, latest: v, saves: 1 }))
      : groupVersions(history.data ?? []).map((g) => ({
          key: g.latest.version,
          latest: g.latest,
          saves: g.versions.length,
        }))
    : []

  return (
    <section className={styles.history} aria-label="Response history">
      <div className={styles.head}>
        <h4 className={styles.title}>History</h4>
        <label className={styles.toggle}>
          <input
            type="checkbox"
            checked={showEverySave}
            onChange={(event) => setShowEverySave(event.target.checked)}
          />
          Show every save
        </label>
      </div>

      {history.isPending ? <Spinner label="Loading history" /> : null}

      {history.isError ? (
        <ErrorBanner
          title="Could not load the history"
          action={<Button onClick={() => void history.refetch()}>Try again</Button>}
        >
          {history.error.message}
        </ErrorBanner>
      ) : null}

      {history.isSuccess && entries.length === 0 ? (
        <p className={styles.empty}>No saved versions yet.</p>
      ) : null}

      {entries.length > 0 ? (
        <ol className={styles.list}>
          {entries.map(({ key, latest, saves }) => {
            const isCurrent = latest.version === currentVersion
            return (
              <li key={key} className={styles.entry}>
                <div className={styles.meta}>
                  <strong>{latest.author ?? 'Someone'}</strong>
                  <span className={styles.when}>
                    {formatDateTime(latest.saved_at)}
                    {showEverySave ? ` · version ${latest.version}` : ''}
                    {saves > 1 ? ` · ${pluralize(saves, 'save')}` : ''}
                  </span>
                  {isCurrent ? <span className={styles.current}>Current</span> : null}
                </div>
                <p className={styles.text}>{latest.text === '' ? '(empty)' : latest.text}</p>
                {isCurrent ? null : (
                  <Button disabled={!canRestore} onClick={() => onRestore(latest.text)}>
                    Restore this version
                  </Button>
                )}
              </li>
            )
          })}
        </ol>
      ) : null}
    </section>
  )
}
