import { useMutation } from '@tanstack/react-query'
import { useMemo } from 'react'

import { matchDocument, type MatchResult } from '@/api'
import { Button, ErrorBanner, Metric, Notice } from '@/components/ui'
import { downloadCsv } from '@/lib/download'
import { pluralize } from '@/lib/format'
import { sortBySimilarity } from '@/lib/sort'

import { AuthorField } from './AuthorField'
import { allResultsCsv, csvFileName, tableCsv } from './exportCsv'
import { LearningNote } from './LearningNote'
import { LiveBadge } from './LiveBadge'
import styles from './MatchResults.module.css'
import { ResultTable } from './ResultTable'
import { TABLE_ORDER, TABLES, type TableId } from './tableSpecs'
import { useAuthorName } from './useAuthorName'
import { useFeedback } from './useFeedback'
import { useResponses } from './useResponses'

interface MatchResultsProps {
  result: MatchResult
  /** Called with the new job's id once "Match again" has queued one; the caller shows it. */
  onMatchAgain?: (jobId: number) => void
}

/** The outcome of matching a document: the counts, the three tables, and the exports. */
export function MatchResults({ result, onMatchAgain }: MatchResultsProps) {
  const [author, setAuthor] = useAuthorName()
  const responses = useResponses(result.document.id, author)
  const feedback = useFeedback(result.document.id, author)
  const rematch = useMutation({ mutationFn: matchDocument })
  const documentId = result.document.id
  const { counts } = result

  // Strongest match first, as in the previous app. Sorted once per result.
  const sorted = useMemo<Record<TableId, MatchResult['deviation']>>(
    () => ({
      deviation: sortBySimilarity(result.deviation),
      historical: sortBySimilarity(result.historical),
      no_match: sortBySimilarity(result.no_match),
    }),
    [result],
  )

  const documentName = result.document.name
  const lookup = (row: MatchResult['deviation'][number]) => responses.get(row.requirement_id)?.text

  return (
    <div>
      <div className={styles.metrics}>
        <Metric label="Total URS requirements" value={counts.total} />
        <Metric
          label="Deviation list matches"
          value={counts.deviation}
          accent="red"
          hint="Matched in the Master Database"
        />
        <Metric
          label="Historical matches"
          value={counts.historical}
          accent="green"
          hint="Matched in previously processed documents"
        />
        <Metric
          label="No match"
          value={counts.no_match}
          accent="blue"
          hint="Needs a response written from scratch"
        />
      </div>

      <p className={styles.caption}>
        Each requirement appears in exactly one table, strongest match first.
      </p>

      {result.learning ? <LearningNote learning={result.learning} /> : null}

      <div className={styles.collab}>
        {result.document.id === null ? (
          <Notice tone="warning">
            This result is not tied to a stored document, so responses cannot be saved. Download the
            CSV instead.
          </Notice>
        ) : (
          <>
            <Notice>
              Responses are saved as you type and shared with everyone viewing this document. If two
              people edit the same one, you choose which to keep.
            </Notice>
            <div className={styles.toolbar}>
              <AuthorField value={author} onChange={setAuthor} />
              <LiveBadge status={responses.liveStatus} />
            </div>
          </>
        )}
        {documentId !== null ? (
          <Notice>
            Mark a match <strong>Correct</strong> or <strong>Wrong</strong> and the system remembers
            it for this requirement and any near-identical one, in every document. Tick several rows
            to mark them together.
          </Notice>
        ) : null}
        {feedback.savedCount > 0 && documentId !== null ? (
          <Notice tone="success">
            {pluralize(feedback.savedCount, 'verdict')} saved. They apply the next time this
            document is matched.{' '}
            {onMatchAgain ? (
              <Button
                disabled={rematch.isPending}
                onClick={() =>
                  rematch.mutate(documentId, {
                    onSuccess: (created) => onMatchAgain(created.job_id),
                  })
                }
              >
                Match again now
              </Button>
            ) : null}
          </Notice>
        ) : null}
        {rematch.isError ? (
          <ErrorBanner title="Could not start the match">{rematch.error.message}</ErrorBanner>
        ) : null}
        {feedback.error ? (
          <ErrorBanner
            title="That verdict was not saved"
            action={<Button onClick={feedback.dismissError}>Dismiss</Button>}
          >
            {feedback.error}
          </ErrorBanner>
        ) : null}
        {responses.loadError ? (
          <ErrorBanner
            title="Could not load the saved responses"
            action={<Button onClick={responses.reload}>Try again</Button>}
          >
            {responses.loadError}. You can read the results, but editing is switched off until they
            load.
          </ErrorBanner>
        ) : null}
      </div>

      {TABLE_ORDER.map((tableId) => (
        <ResultTable
          key={tableId}
          spec={TABLES[tableId]}
          rows={sorted[tableId]}
          responses={responses}
          feedback={feedback}
          onDownload={() =>
            downloadCsv(
              csvFileName(TABLES[tableId].fileStem, documentName),
              tableCsv(TABLES[tableId], sorted[tableId], lookup),
            )
          }
        />
      ))}

      <div className={styles.exportAll}>
        <h3>Export all results</h3>
        <p>All three tables in one file, with a column saying which table each row is in.</p>
        <Button
          variant="primary"
          onClick={() =>
            downloadCsv(
              csvFileName('all_matching_results', documentName),
              allResultsCsv(result, lookup),
            )
          }
        >
          Download all results as CSV
        </Button>
      </div>
    </div>
  )
}
