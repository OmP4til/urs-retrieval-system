import { memo } from 'react'

import type { MatchRow, ReviewerResponse } from '@/api'
import { cx } from '@/lib/cx'
import { truncate } from '@/lib/format'

import { ResponseCell } from './ResponseCell'
import styles from './ResultTable.module.css'
import { SimilarityBar } from './SimilarityBar'
import type { TableSpec } from './tableSpecs'
import type { Responses } from './useResponses'

interface ResultRowProps {
  spec: TableSpec
  row: MatchRow
  /** What is stored for this requirement, or undefined if nobody has written a response. */
  saved: ReviewerResponse | undefined
  canSave: boolean
  onSave: Responses['save']
}

/**
 * One requirement. Memoised: a response arriving for one requirement must not re-render
 * the other 300-odd rows, so every prop is a primitive, a stable object or a stable callback.
 */
export const ResultRow = memo(function ResultRow({
  spec,
  row,
  saved,
  canSave,
  onSave,
}: ResultRowProps) {
  return (
    <tr>
      {spec.columns.map((column) => {
        const wide = column.wide ? styles.wide : undefined

        if (column.kind === 'similarity') {
          return (
            <td key={column.id} className={styles.cell}>
              <SimilarityBar value={row.similarity} />
            </td>
          )
        }
        if (column.kind === 'response') {
          return (
            <td key={column.id} className={cx(styles.cell, wide)}>
              <ResponseCell
                requirementId={row.requirement_id}
                label={`${column.header} for: ${truncate(row.requirement, 80)}`}
                defaultText={column.text(row)}
                saved={saved}
                canSave={canSave}
                onSave={onSave}
              />
            </td>
          )
        }
        return (
          <td key={column.id} className={cx(styles.cell, wide)}>
            {column.text(row)}
          </td>
        )
      })}
    </tr>
  )
})
