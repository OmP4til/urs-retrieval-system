import { ApiError, request } from './client'
import type { ResponseVersion, ReviewerResponse } from './types'

export function listResponses(documentId: number): Promise<ReviewerResponse[]> {
  return request<ReviewerResponse[]>(`/documents/${documentId}/responses`)
}

/** Someone saved a newer version first. `current` is what is stored now. */
export class ResponseConflict extends Error {
  readonly current: ReviewerResponse

  constructor(message: string, current: ReviewerResponse) {
    super(message)
    this.name = 'ResponseConflict'
    this.current = current
  }
}

export interface SaveResponseOptions {
  documentId: number
  requirementId: number
  text: string
  /** The version of the response being edited; 0 if none had been saved. */
  basedOnVersion: number
  /** A display name. There is no login, so this is a label, not proof. */
  author?: string
}

function isReviewerResponse(value: unknown): value is ReviewerResponse {
  if (typeof value !== 'object' || value === null) return false
  const candidate = value as Record<string, unknown>
  return (
    typeof candidate.requirement_id === 'number' &&
    typeof candidate.text === 'string' &&
    typeof candidate.version === 'number'
  )
}

/**
 * Save a response. Resolves with the saved response; rejects with a `ResponseConflict`
 * if someone else saved since `basedOnVersion`, and with an `ApiError` for anything else.
 */
export async function saveResponse({
  documentId,
  requirementId,
  text,
  basedOnVersion,
  author,
}: SaveResponseOptions): Promise<ReviewerResponse> {
  try {
    return await request<ReviewerResponse>(`/documents/${documentId}/responses/${requirementId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        based_on_version: basedOnVersion,
        ...(author ? { author } : {}),
      }),
    })
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) {
      const current = (error.body as { current?: unknown } | null)?.current
      if (isReviewerResponse(current)) throw new ResponseConflict(error.detail, current)
    }
    throw error
  }
}

/**
 * Every saved version of one response, newest first. Overwritten answers are in here: to
 * bring one back, save its text again (that makes a new version on top).
 */
export function getResponseHistory(
  documentId: number,
  requirementId: number,
): Promise<ResponseVersion[]> {
  return request<ResponseVersion[]>(`/documents/${documentId}/responses/${requirementId}/history`)
}
