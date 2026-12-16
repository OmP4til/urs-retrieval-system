import { memo } from 'react'

import type { MatchRow, ReviewerResponse, VerdictKind } from '@/api'
import { cx } from '@/lib/cx'
import { truncate } from '@/lib/format'

import { ClampedText } from './ClampedText'
import { ResponseCell } from './ResponseCell'
import styles from './ResultCard.module.css'
import { SimilarityBar } from './SimilarityBar'
import { VERDICT_AFTER, type Column, type TableSpec } from './tableSpecs'
import { isJudgeable } from './useFeedback'
import type { Responses } from './useResponses'
import { VerdictButtons } from './VerdictButtons'

interface ResultCardProps {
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
 * One requirement: what the new document asks and what was found for it, side by side, with the
 * response underneath. Memoised: a response arriving for one requirement must not re-render the
 * others, so every prop is a primitive, a stable object or a stable callback.
 */
export const ResultCard = memo(function ResultCard({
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
}: ResultCardProps) {
  const judgeable = isJudgeable(row)
  const subject = truncate(row.requirement, 80)
  const column = (id: string): Column | undefined => spec.columns.find((c) => c.id === id)
  const requirement = column('requirement')
  const matched = column(VERDICT_AFTER)
  const history = column('history')
  const response = column('response')
  const source = column('source')
  const tags = [column('category'), column('priority')].filter((c) => c !== undefined)
  // Most matches carry no comment; an empty box beside every response would only take room.
  const past = history?.text(row).trim() ?? ''
  const comments = past === 'No comments' ? '' : past

  const responseBlock = response ? (
    <div className={styles.block}>
      <h4 className={styles.label}>{response.header}</h4>
      <ResponseCell
        requirementId={row.requirement_id}
        label={`${response.header} for: ${subject}`}
        defaultText={response.text(row)}
        saved={saved}
        canSave={canSave}
        onSave={onSave}
      />
    </div>
  ) : null

  return (
    <li className={styles.item}>
      <article
        className={cx(styles.card, verdict === 'incorrect' && styles.rejected)}
        aria-label={subject}
      >
        <div className={styles.meta}>
          {spec.judge ? (
            <input
              type="checkbox"
              className={styles.tick}
              checked={selected}
              disabled={!judgeable || !canJudge}
              aria-label={`Select: ${subject}`}
              onChange={(event) => {
                if (row.requirement_id !== null) onSelect(row.requirement_id, event.target.checked)
              }}
            />
          ) : null}
          {column('similarity') ? <SimilarityBar value={row.similarity} /> : null}
          {tags.map((tag) => (
            <span key={tag.id} className={styles.tag}>
              <span className="visually-hidden">{tag.header}: </span>
              {tag.text(row)}
            </span>
          ))}
          {source ? (
            <span className={styles.source}>
              <span className="visually-hidden">{source.header}: </span>
              {source.text(row)}
            </span>
          ) : null}
        </div>

        <div className={styles.compare}>
          {requirement ? (
            <div className={cx(styles.block, styles.judged)}>
              <h4 className={styles.label}>{requirement.header}</h4>
              <ClampedText text={requirement.text(row)} />
            </div>
          ) : null}

          {matched ? (
            <section className={cx(styles.block, styles.match)} aria-label={matched.header}>
              <div className={styles.matchHead}>
                <h4 className={styles.label}>{matched.header}</h4>
                {/* Beside the match it judges, so it is never scrolled out of sight. */}
                {spec.judge ? (
                  <VerdictButtons
                    subject={subject}
                    verdict={verdict}
                    disabled={!judgeable || !canJudge}
                    onMark={(next) => onMark([row], next)}
                  />
                ) : null}
              </div>
              <div className={styles.judged}>
                <ClampedText text={matched.text(row)} />
              </div>
              {row.feedback ? (
                <span className={styles.badge}>{FEEDBACK_NOTE[row.feedback]}</span>
              ) : null}
            </section>
          ) : (
            responseBlock
          )}
        </div>

        {matched ? (
          <div className={cx(styles.compare, styles.below, !comments && styles.single)}>
            {history && comments ? (
              <div className={styles.block}>
                <h4 className={styles.label}>{history.header}</h4>
                <ClampedText text={comments} />
              </div>
            ) : null}
            {responseBlock}
          </div>
        ) : null}
      </article>
    </li>
  )
})
