import { Fragment, useCallback, useId, useMemo, useState } from 'react'

import type { MatchRow } from '@/api'
import { Button, EmptyState } from '@/components/ui'
import { cx } from '@/lib/cx'
import { pluralize } from '@/lib/format'

import type { IndexedRow } from './filterRows'
import { ResultRow } from './ResultRow'
import styles from './ResultTable.module.css'
import { tableAnchor, VERDICT_AFTER, type TableSpec } from './tableSpecs'
import { isJudgeable, type Feedback } from './useFeedback'
import type { Responses } from './useResponses'

interface ResultTableProps {
  spec: TableSpec
  /** The rows to show: all of the table's, or those that match the search. */
  entries: readonly IndexedRow[]
  /** How many rows the table holds before any search. */
  total: number
  responses: Responses
  feedback: Feedback
  onDownload: () => void
}

/**
 * One of the three result tables: header with count, the rows, and a CSV download.
 * The two tables that hold matches also let a reviewer mark a match correct or wrong, one at a
 * time or several at once by ticking rows.
 */
export function ResultTable({
  spec,
  entries,
  total,
  responses,
  feedback,
  onDownload,
}: ResultTableProps) {
  const headingId = useId()
  const rows = useMemo(() => entries.map((entry) => entry.row), [entries])
  const [selected, setSelected] = useState<ReadonlySet<number>>(new Set())

  const judgeableIds = useMemo(
    () => rows.filter(isJudgeable).map((row) => row.requirement_id),
    [rows],
  )
  // Only ids still in this table count: rows leave it when the document is matched again.
  const chosen = useMemo(
    () => new Set(judgeableIds.filter((id) => selected.has(id))),
    [judgeableIds, selected],
  )
  const allChosen = judgeableIds.length > 0 && chosen.size === judgeableIds.length

  const select = useCallback((requirementId: number, on: boolean) => {
    setSelected((current) => {
      const next = new Set(current)
      if (on) next.add(requirementId)
      else next.delete(requirementId)
      return next
    })
  }, [])

  const { mark } = feedback
  const markRows = useCallback(
    (target: readonly MatchRow[], verdict: Parameters<Feedback['mark']>[1]) => {
      void mark(target, verdict)
    },
    [mark],
  )
  // Ticks on rows a search is hiding are left alone: "N selected" counts only what is on screen.
  const unselect = (ids: ReadonlySet<number>) =>
    setSelected((current) => new Set([...current].filter((id) => !ids.has(id))))
  const markChosen = (verdict: Parameters<Feedback['mark']>[1]) => {
    markRows(
      rows.filter((row) => row.requirement_id !== null && chosen.has(row.requirement_id)),
      verdict,
    )
    unselect(chosen)
  }

  return (
    <section
      id={tableAnchor(spec.id)}
      tabIndex={-1}
      className={cx(styles.section, styles[spec.accent])}
      aria-labelledby={headingId}
    >
      <div className={styles.head}>
        <span className={styles.number} aria-hidden="true">
          {spec.number}
        </span>
        <div className={styles.titles}>
          <h3 id={headingId} className={styles.title}>
            {spec.title}
          </h3>
          <p className={styles.subtitle}>{spec.subtitle}</p>
        </div>
        <span className={styles.count}>
          {rows.length === total
            ? pluralize(total, 'requirement')
            : `${rows.length.toLocaleString('en-US')} of ${pluralize(total, 'requirement')}`}
        </span>
      </div>

      {total === 0 ? (
        <EmptyState title={spec.emptyMessage} />
      ) : rows.length === 0 ? (
        <EmptyState title="No requirement in this table matches the search" />
      ) : (
        <>
          {spec.judge && chosen.size > 0 ? (
            <div
              className={styles.bulk}
              role="group"
              aria-label={`Actions for the selected ${spec.title} rows`}
            >
              <span>{chosen.size} selected</span>
              <Button onClick={() => markChosen('correct')}>Mark selected correct</Button>
              <Button onClick={() => markChosen('incorrect')}>Mark selected wrong</Button>
              <Button variant="ghost" onClick={() => unselect(chosen)}>
                Clear selection
              </Button>
            </div>
          ) : null}

          {/* A scrollable region must be focusable, or keyboard users cannot scroll it. */}
          <div
            className={styles.scroll}
            role="region"
            aria-label={`${spec.title} table`}
            tabIndex={0}
          >
            <table className={styles.table}>
              <thead>
                <tr>
                  {spec.judge ? (
                    <th scope="col" className={cx(styles.header, styles.narrow)}>
                      <input
                        type="checkbox"
                        checked={allChosen}
                        disabled={!feedback.canJudge || judgeableIds.length === 0}
                        aria-label={`Select every row in ${spec.title}`}
                        onChange={(event) =>
                          event.target.checked
                            ? setSelected((current) => new Set([...current, ...judgeableIds]))
                            : unselect(new Set(judgeableIds))
                        }
                      />
                    </th>
                  ) : null}
                  {spec.columns.map((column) => (
                    <Fragment key={column.id}>
                      <th scope="col" className={cx(styles.header, column.wide && styles.wide)}>
                        {column.header}
                      </th>
                      {/* Beside the match it judges, so it is never scrolled out of sight. */}
                      {spec.judge && column.id === VERDICT_AFTER ? (
                        <th scope="col" className={styles.header}>
                          Is this match right?
                        </th>
                      ) : null}
                    </Fragment>
                  ))}
                </tr>
              </thead>
              <tbody>
                {entries.map(({ row, index }) => (
                  <ResultRow
                    key={`${index}|${row.requirement}`}
                    spec={spec}
                    row={row}
                    saved={responses.get(row.requirement_id)}
                    canSave={responses.canSave}
                    onSave={responses.save}
                    verdict={feedback.get(row)}
                    canJudge={feedback.canJudge}
                    selected={row.requirement_id !== null && chosen.has(row.requirement_id)}
                    onSelect={select}
                    onMark={markRows}
                  />
                ))}
              </tbody>
            </table>
          </div>
          <div className={styles.footer}>
            <Button onClick={onDownload}>Download {spec.title} as CSV</Button>
          </div>
        </>
      )}
    </section>
  )
}
