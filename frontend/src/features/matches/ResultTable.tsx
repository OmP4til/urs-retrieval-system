import { useCallback, useMemo, useState } from 'react'

import type { MatchRow } from '@/api'
import { Button, EmptyState, Icon } from '@/components/ui'
import { cx } from '@/lib/cx'
import { pluralize } from '@/lib/format'

import type { IndexedRow } from './filterRows'
import { Pagination } from './Pagination'
import { ResultRow } from './ResultRow'
import styles from './ResultTable.module.css'
import { tableAnchor, tabId, type TableSpec } from './tableSpecs'
import { isJudgeable, type Feedback } from './useFeedback'
import type { Responses } from './useResponses'

/** Rows drawn at once. A large URS has several hundred requirements in one list. */
export const PAGE_SIZE = 25

interface ResultTableProps {
  spec: TableSpec
  /** The rows to show: all of the list's, or those that match the search. */
  entries: readonly IndexedRow[]
  /** How many rows the list holds before any search. */
  total: number
  /** False for the lists behind the other tabs. They stay mounted, so ticks and drafts keep. */
  active: boolean
  /** What is being searched for; a new search starts again from the first page. */
  searchKey: string
  responses: Responses
  feedback: Feedback
  onDownload: () => void
}

/**
 * One of the three result lists, shown under its tab: the requirements a page at a time, and a CSV
 * download of all of them. The two lists that hold matches let a reviewer mark a match correct or
 * wrong, one at a time or several at once by ticking rows.
 */
export function ResultTable({
  spec,
  entries,
  total,
  active,
  searchKey,
  responses,
  feedback,
  onDownload,
}: ResultTableProps) {
  const rows = useMemo(() => entries.map((entry) => entry.row), [entries])
  const [selected, setSelected] = useState<ReadonlySet<number>>(new Set())
  const [position, setPosition] = useState({ searchKey, page: 0 })
  const lastPage = Math.max(0, Math.ceil(entries.length / PAGE_SIZE) - 1)
  const page = position.searchKey === searchKey ? Math.min(position.page, lastPage) : 0
  const onThisPage = entries.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE)

  const judgeableIds = useMemo(
    () => rows.filter(isJudgeable).map((row) => row.requirement_id),
    [rows],
  )
  // Only ids still in this list count: rows leave it when the document is matched again.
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
  // Ticks on rows a search is hiding are left alone: "N selected" counts only what it is showing.
  const unselect = (ids: ReadonlySet<number>) =>
    setSelected((current) => new Set([...current].filter((id) => !ids.has(id))))
  const markChosen = (verdict: Parameters<Feedback['mark']>[1]) => {
    markRows(
      rows.filter((row) => row.requirement_id !== null && chosen.has(row.requirement_id)),
      verdict,
    )
    unselect(chosen)
  }

  const goTo = (next: number) => {
    setPosition({ searchKey, page: next })
    // The new page starts at the top of the list, not wherever the buttons were.
    document.getElementById(tableAnchor(spec.id))?.scrollIntoView?.({ block: 'start' })
  }

  const count =
    rows.length === total
      ? pluralize(total, 'requirement')
      : `${rows.length.toLocaleString('en-US')} of ${pluralize(total, 'requirement')}`

  return (
    <div
      id={tableAnchor(spec.id)}
      role="tabpanel"
      aria-labelledby={tabId(spec.id)}
      hidden={!active}
      className={cx(styles.panel, styles[spec.accent])}
    >
      <div className={styles.head}>
        <div>
          <h3 className={styles.title}>{spec.title}</h3>
          <p className={styles.subtitle}>
            {spec.subtitle} · <span className={styles.count}>{count}</span>
          </p>
        </div>
        {total > 0 ? (
          <Button onClick={onDownload}>
            <Icon name="download" />
            Download {spec.title} as CSV
          </Button>
        ) : null}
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
              <strong>{chosen.size} selected</strong>
              <Button onClick={() => markChosen('correct')}>Mark selected correct</Button>
              <Button onClick={() => markChosen('incorrect')}>Mark selected wrong</Button>
              <Button variant="ghost" onClick={() => unselect(chosen)}>
                Clear selection
              </Button>
            </div>
          ) : null}

          <div className={styles.sheet} role="region" aria-label={`${spec.title} results`}>
            <table className={styles.table}>
              <thead>
                <tr>
                  {spec.judge ? (
                    <th scope="col" className={styles.tickHead}>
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
                  <th scope="col" className={spec.judge ? styles.askedHead : undefined}>
                    Your requirement
                  </th>
                  {spec.judge ? (
                    <th scope="col" className={styles.foundHead}>
                      Already answered as
                    </th>
                  ) : null}
                  <th scope="col">Your response</th>
                </tr>
              </thead>
              <tbody>
                {onThisPage.map(({ row, index }) => (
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
          <Pagination
            page={page}
            pageSize={PAGE_SIZE}
            total={entries.length}
            label={spec.title}
            onPage={goTo}
          />
        </>
      )}
    </div>
  )
}
