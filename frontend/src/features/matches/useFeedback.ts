import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useMemo, useState } from 'react'

import {
  listFeedback,
  queryKeys,
  saveFeedback,
  type FeedbackItem,
  type FeedbackVerdict,
  type MatchRow,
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
  author: string | null,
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
      author,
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
 */
export function useFeedback(documentId: number | null, author: string): Feedback {
  const queryClient = useQueryClient()
  const [savedCount, setSavedCount] = useState(0)
  const [error, setError] = useState<string | null>(null)

  const query = useQuery({
    queryKey: queryKeys.feedback(documentId ?? -1),
    queryFn: () => listFeedback(documentId ?? -1),
    enabled: documentId !== null,
    staleTime: Infinity,
  })

  const byPair = useMemo(
    () =>
      new Map((query.data ?? []).map((v) => [keyOf(v.requirement_id, v.matched_requirement), v])),
    [query.data],
  )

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
      const key = queryKeys.feedback(documentId)
      const before = queryClient.getQueryData<FeedbackVerdict[]>(key) ?? []
      setError(null)
      queryClient.setQueryData<FeedbackVerdict[]>(
        key,
        applyVerdicts(before, targets, verdict, author || null),
      )
      try {
        await saveFeedback({
          documentId,
          items: targets.map((row) => toItem(row, verdict)),
          author,
        })
        setSavedCount((count) => count + targets.length)
      } catch (failure) {
        queryClient.setQueryData<FeedbackVerdict[]>(key, before)
        setError(failure instanceof Error ? failure.message : 'The verdict could not be saved.')
      }
    },
    [documentId, author, queryClient],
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
