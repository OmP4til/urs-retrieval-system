import { Fragment, memo } from 'react'

import type { MatchRow, ReviewerResponse, VerdictKind } from '@/api'
import { cx } from '@/lib/cx'
import { truncate } from '@/lib/format'

import { ResponseCell } from './ResponseCell'
import styles from './ResultTable.module.css'
import { SimilarityBar } from './SimilarityBar'
import { VERDICT_AFTER, type Column, type TableSpec } from './tableSpecs'
import { isJudgeable } from './useFeedback'
import type { Responses } from './useResponses'
import { VerdictButtons } from './VerdictButtons'

interface ResultRowProps {
  spec: TableSpec
  row: MatchRow
  /** What is stored for this requirement, or undefined if nobody has written a response. */
  saved: ReviewerResponse | undefined
  canSave: boolean
  onSave: Responses['save']
  /** The reviewers' verdict on this row's match, if any. */
  verdict: VerdictKind | undefined
  /** True once verdicts have loaded, so marking starts from the real state. */
  canJudge: boolean
  selected: boolean
  onSelect: (requirementId: number, selected: boolean) => void
  onMark: (rows: readonly MatchRow[], verdict: VerdictKind | 'cleared') => void
}

const FEEDBACK_NOTE = {
  confirmed: 'Confirmed by a reviewer',
  learned: 'Learned from a similar requirement a reviewer confirmed',
} as const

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
  verdict,
  canJudge,
  selected,
  onSelect,
  onMark,
}: ResultRowProps) {
  const judgeable = isJudgeable(row)
  const subject = truncate(row.requirement, 80)

  /** What one column shows for this row. */
  function renderCell(column: Column) {
    const wide = column.wide ? styles.wide : undefined
    const compact = column.compact ? styles.compact : undefined

    if (column.kind === 'similarity') {
      return (
        <td className={styles.cell}>
          <SimilarityBar value={row.similarity} />
        </td>
      )
    }
    if (column.kind === 'response') {
      return (
        <td className={cx(styles.cell, wide)}>
          <ResponseCell
            requirementId={row.requirement_id}
            label={`${column.header} for: ${subject}`}
            defaultText={column.text(row)}
            saved={saved}
            canSave={canSave}
            onSave={onSave}
          />
        </td>
      )
    }
    return (
      <td className={cx(styles.cell, wide, compact)}>
        {column.text(row)}
        {column.id === 'matched' && row.feedback ? (
          <span className={styles.badge}>{FEEDBACK_NOTE[row.feedback]}</span>
        ) : null}
      </td>
    )
  }

  return (
    <tr className={cx(verdict === 'incorrect' && styles.rejected)}>
      {spec.judge ? (
        <td className={cx(styles.cell, styles.narrow)}>
          <input
            type="checkbox"
            checked={selected}
            disabled={!judgeable || !canJudge}
            aria-label={`Select: ${subject}`}
            onChange={(event) => {
              if (row.requirement_id !== null) onSelect(row.requirement_id, event.target.checked)
            }}
          />
        </td>
      ) : null}
      {spec.columns.map((column) => (
        <Fragment key={column.id}>
          {renderCell(column)}
          {/* Beside the match it judges, so it is never scrolled out of sight. */}
          {spec.judge && column.id === VERDICT_AFTER ? (
            <td className={cx(styles.cell, styles.verdictCell)}>
              <VerdictButtons
                subject={subject}
                verdict={verdict}
                disabled={!judgeable || !canJudge}
                onMark={(next) => onMark([row], next)}
              />
            </td>
          ) : null}
        </Fragment>
      ))}
    </tr>
  )
})
