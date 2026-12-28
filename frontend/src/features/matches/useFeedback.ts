import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useMemo, useState } from 'react'

import {
  listFeedback,
  queryKeys,
  saveFeedback,
  type FeedbackItem,
  type FeedbackVerdict,
  type MatchRow,
  type SaveFeedbackOptions,
  type VerdictKind,
} from '@/api'

/** A row a reviewer can pass judgement on: it has a stored requirement and a candidate match. */
export type JudgeableRow = MatchRow & { requirement_id: number; layer: 'master' | 'historical' }

export function isJudgeable(row: MatchRow): row is JudgeableRow {
  return (
    row.requirement_id !== null &&
    (row.layer === 'master' || row.layer === 'historical') &&
    row.matched_requirement !== '' &&
    row.error === null
  )
}

const keyOf = (requirementId: number, matched: string) => `${requirementId}\u0000${matched}`

/** The verdict list after `rows` are marked `verdict`: replaced, or removed when cleared. */
export function applyVerdicts(
  list: readonly FeedbackVerdict[],
  rows: readonly JudgeableRow[],
  verdict: VerdictKind | 'cleared',
): FeedbackVerdict[] {
  const touched = new Set(rows.map((r) => keyOf(r.requirement_id, r.matched_requirement)))
  const kept = list.filter((v) => !touched.has(keyOf(v.requirement_id, v.matched_requirement)))
  if (verdict === 'cleared') return kept
  return [
    ...kept,
    ...rows.map((r) => ({
      requirement_id: r.requirement_id,
      matched_requirement: r.matched_requirement,
      verdict,
      layer: r.layer,
      // The server adds the name and the time; the list has them when it is next loaded.
      author: null,
      created_at: null,
    })),
  ]
}

function toItem(row: JudgeableRow, verdict: VerdictKind | 'cleared'): FeedbackItem {
  return {
    requirement_id: row.requirement_id,
    verdict,
    layer: row.layer,
    matched_requirement: row.matched_requirement,
    match_source: row.match_source,
    ...(row.deviation_id ? { deviation_id: row.deviation_id } : {}),
    comments: row.comments,
    similarity: row.similarity,
  }
}

/** Verdicts shown at once while the server is still storing them. */
interface PendingMark {
  rows: readonly JudgeableRow[]
  verdict: VerdictKind | 'cleared'
}

export interface Feedback {
  /** The reviewers' current verdict on this row's match, if anyone has given one. */
  get: (row: MatchRow) => VerdictKind | undefined
  /** True once the saved verdicts have loaded, so marking starts from the real state. */
  canJudge: boolean
  /** Mark rows right or wrong, or withdraw a verdict (`cleared`). Shown at once; undone if it fails. */
  mark: (rows: readonly MatchRow[], verdict: VerdictKind | 'cleared') => Promise<void>
  /** Verdicts saved since this page opened. They apply the next time the document is matched. */
  savedCount: number
  error: string | null
  dismissError: () => void
}

/**
 * Reviewers' verdicts on a document's matches. A verdict is remembered by the server and used the
 * next time anything is matched; this hook only records it and shows what has been recorded.
 * `documentId` null means results with nothing stored to judge against.
 *
 * The query cache holds only what the server has stored. Verdicts still being saved are laid over
 * it, so when one fails, taking it away leaves every other verdict as it was.
 */
export function useFeedback(documentId: number | null): Feedback {
  const queryClient = useQueryClient()
  const [savedCount, setSavedCount] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState<readonly PendingMark[]>([])

  // One at a time, in the order they were given: the server keeps the newest verdict it receives,
  // so two quick changes to the same match must not overtake each other.
  const { mutateAsync: save } = useMutation({
    mutationFn: (options: SaveFeedbackOptions) => saveFeedback(options),
    scope: { id: `feedback-${documentId ?? 'none'}` },
    // Try even if the browser believes it is offline, so a failure is reported, not left waiting.
    networkMode: 'always',
  })

  const query = useQuery({
    queryKey: queryKeys.feedback(documentId ?? -1),
    queryFn: () => listFeedback(documentId ?? -1),
    enabled: documentId !== null,
    staleTime: Infinity,
  })

  const byPair = useMemo(() => {
    const shown = pending.reduce<readonly FeedbackVerdict[]>(
      (list, { rows, verdict }) => applyVerdicts(list, rows, verdict),
      query.data ?? [],
    )
    return new Map(shown.map((v) => [keyOf(v.requirement_id, v.matched_requirement), v]))
  }, [query.data, pending])

  const get = useCallback(
    (row: MatchRow) =>
      row.requirement_id === null
        ? undefined
        : byPair.get(keyOf(row.requirement_id, row.matched_requirement))?.verdict,
    [byPair],
  )

  const mark = useCallback(
    async (rows: readonly MatchRow[], verdict: VerdictKind | 'cleared') => {
      const targets = rows.filter(isJudgeable)
      if (documentId === null || targets.length === 0) return
      const mine: PendingMark = { rows: targets, verdict }
      setError(null)
      setPending((marks) => [...marks, mine])
      try {
        await save({ documentId, items: targets.map((row) => toItem(row, verdict)) })
        queryClient.setQueryData<FeedbackVerdict[]>(queryKeys.feedback(documentId), (saved) =>
          applyVerdicts(saved ?? [], targets, verdict),
        )
        setSavedCount((count) => count + targets.length)
      } catch (failure) {
        setError(failure instanceof Error ? failure.message : 'The verdict could not be saved.')
      } finally {
        setPending((marks) => marks.filter((mark) => mark !== mine))
      }
    },
    [documentId, queryClient, save],
  )

  return {
    get,
    canJudge: documentId !== null && query.isSuccess,
    mark,
    savedCount,
    error,
    dismissError: () => setError(null),
  }
}
