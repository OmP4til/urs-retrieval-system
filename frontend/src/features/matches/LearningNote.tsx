import type { LearningInfo } from '@/api'
import { Notice } from '@/components/ui'
import { pluralize } from '@/lib/format'

/** What reviewers' earlier verdicts did to this run, so a change in the results is never a mystery. */
export function LearningNote({ learning }: { learning: LearningInfo }) {
  const {
    confirmed,
    inherited,
    candidates_excluded: excluded,
    historical_threshold: threshold,
  } = learning
  const parts: string[] = []
  if (confirmed > 0)
    parts.push(`${pluralize(confirmed, 'match', 'matches')} used as a reviewer confirmed`)
  if (inherited > 0) {
    parts.push(
      `${pluralize(inherited, 'match', 'matches')} carried over from a near-identical requirement`,
    )
  }
  if (excluded > 0) {
    parts.push(
      `${pluralize(excluded, 'requirement')} given a different match because the first was marked wrong`,
    )
  }
  if (threshold.learned) {
    parts.push(
      `historical matches are accepted from ${threshold.value.toFixed(2)} (it was ${threshold.base.toFixed(2)}) because of reviewers’ verdicts`,
    )
  }
  if (parts.length === 0) return null

  return (
    <Notice>
      <strong>Shaped by reviewers’ verdicts:</strong> {parts.join('; ')}.
    </Notice>
  )
}
