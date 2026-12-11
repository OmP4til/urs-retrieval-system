import { request } from './client'
import type { FeedbackItem, FeedbackSummary, FeedbackVerdict } from './types'

/** The reviewers' current verdicts on a document's matches. */
export function listFeedback(documentId: number): Promise<FeedbackVerdict[]> {
  return request<FeedbackVerdict[]>(`/documents/${documentId}/feedback`)
}

export interface SaveFeedbackOptions {
  documentId: number
  items: readonly FeedbackItem[]
  /** A display name. There is no login, so this is a label, not proof. */
  author?: string
}

/**
 * Record verdicts. They take effect the next time the document is matched: confirmed matches
 * are used as confirmed, wrong ones are not offered again, and near-identical requirements follow.
 */
export function saveFeedback({
  documentId,
  items,
  author,
}: SaveFeedbackOptions): Promise<FeedbackVerdict[]> {
  return request<FeedbackVerdict[]>(`/documents/${documentId}/feedback`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ items, ...(author ? { author } : {}) }),
  })
}

/** How much reviewers have taught it, and the accept threshold now in use. */
export function getFeedbackSummary(): Promise<FeedbackSummary> {
  return request<FeedbackSummary>('/feedback/summary')
}
