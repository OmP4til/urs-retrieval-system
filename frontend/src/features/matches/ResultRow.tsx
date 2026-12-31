import { memo } from 'react'

import type { MatchRow, ReviewerResponse, VerdictKind } from '@/api'
import { PictureNote } from '@/components/pictures'
import { cx } from '@/lib/cx'
import { truncate } from '@/lib/format'

import { ClampedText } from './ClampedText'
import { MatchBadge } from './MatchBadge'
import { ResponseCell } from './ResponseCell'
import styles from './ResultTable.module.css'
import { VERDICT_AFTER, type Column, type TableSpec } from './tableSpecs'
import { isJudgeable } from './useFeedback'
import type { Responses } from './useResponses'
import { UseCommentButton } from './UseCommentButton'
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
 * One requirement on one row, read left to right: what is asked, how it was answered before, and
 * what to reply. Memoised: a response arriving for one requirement must not re-render the others,
 * so every prop is a primitive, a stable object or a stable callback.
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
  const column = (id: string): Column | undefined => spec.columns.find((c) => c.id === id)
  const requirement = column('requirement')
  const matched = column(VERDICT_AFTER)
  const response = column('response')
  const source = column('source')
  const tags = [column('category'), column('priority')].filter((c) => c !== undefined)
  // Most matches carry no comment; saying so on every row would only be noise.
  const past = column('history')?.text(row).trim() ?? ''
  const comment = past === 'No comments' ? '' : past

  return (
    <tr className={cx(verdict === 'incorrect' && styles.rejected)} aria-label={subject}>
      {spec.judge ? (
        <td className={styles.tick}>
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

      <td className={styles.asked}>
        {requirement ? <ClampedText text={requirement.text(row)} /> : null}
        <PictureNote picture={row.requirement_picture} text={row.requirement} subject={subject} />
        <p className={styles.tags}>
          {tags.map((tag) => (
            <span key={tag.id}>
              <span className="visually-hidden">{tag.header}: </span>
              {tag.text(row)}
            </span>
          ))}
        </p>
      </td>

      {matched ? (
        <td className={styles.found}>
          <div className={styles.verdictLine}>
            <MatchBadge value={row.similarity} />
            {source ? (
              <span className={styles.source}>
                <span className="visually-hidden">{source.header}: </span>
                {source.text(row)}
              </span>
            ) : null}
            {row.match_customer ? (
              <span className={cx(styles.customer, row.same_customer && styles.sameCustomer)}>
                {row.same_customer ? 'Same customer: ' : 'From '}
                {row.match_customer}
              </span>
            ) : null}
            {/* Above the match it judges, in the same cell, so the two are never apart. */}
            {spec.judge ? (
              <span className={styles.judge}>
                <VerdictButtons
                  subject={subject}
                  verdict={verdict}
                  disabled={!judgeable || !canJudge}
                  onMark={(next) => onMark([row], next)}
                />
              </span>
            ) : null}
          </div>
          <div className={styles.matched}>
            <ClampedText text={matched.text(row)} />
          </div>
          <PictureNote
            picture={row.matched_picture}
            text={row.matched_requirement}
            subject={`the match of ${subject}`}
          />
          {comment ? (
            <div className={styles.comment}>
              <strong>Comment given then:</strong>
              <ClampedText text={comment} />
              <PictureNote
                picture={row.comment_picture}
                text={comment}
                subject={`the comment given to ${subject}`}
              />
              {response && row.requirement_id !== null ? (
                <UseCommentButton
                  comment={comment}
                  requirementId={row.requirement_id}
                  saved={saved}
                  canSave={canSave}
                  onSave={onSave}
                />
              ) : null}
            </div>
          ) : null}
          {row.feedback ? <p className={styles.learned}>{FEEDBACK_NOTE[row.feedback]}</p> : null}
        </td>
      ) : null}

      {response ? (
        <td className={styles.reply}>
          <ResponseCell
            requirementId={row.requirement_id}
            label={`${response.header} for: ${subject}`}
            defaultText={response.text(row)}
            saved={saved}
            canSave={canSave}
            onSave={onSave}
          />
        </td>
      ) : null}
    </tr>
  )
})
