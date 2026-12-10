import { useId } from 'react'

import type { MatchRow } from '@/api'
import { Button, EmptyState } from '@/components/ui'
import { cx } from '@/lib/cx'
import { pluralize } from '@/lib/format'

import { ResultRow } from './ResultRow'
import styles from './ResultTable.module.css'
import type { TableSpec } from './tableSpecs'
import type { Responses } from './useResponses'

interface ResultTableProps {
  spec: TableSpec
  rows: readonly MatchRow[]
  responses: Responses
  onDownload: () => void
}

/** One of the three result tables: header with count, the rows, and a CSV download. */
export function ResultTable({ spec, rows, responses, onDownload }: ResultTableProps) {
  const headingId = useId()

  return (
    <section className={cx(styles.section, styles[spec.accent])} aria-labelledby={headingId}>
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
        <span className={styles.count}>{pluralize(rows.length, 'requirement')}</span>
      </div>

      {rows.length === 0 ? (
        <EmptyState title={spec.emptyMessage} />
      ) : (
        <>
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
                  {spec.columns.map((column) => (
                    <th
                      key={column.id}
                      scope="col"
                      className={cx(styles.header, column.wide && styles.wide)}
                    >
                      {column.header}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, index) => (
                  <ResultRow
                    key={`${index}|${row.requirement}`}
                    spec={spec}
                    row={row}
                    saved={responses.get(row.requirement_id)}
                    canSave={responses.canSave}
                    onSave={responses.save}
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
