/**
 * The shapes the server returns. They mirror api/schemas.py and
 * docs/API_CONTRACT.md; when one changes, change the other.
 */

export type Mode = 'match' | 'store' | 'comments'

export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'

export interface Health {
  status: 'ok' | 'degraded'
  requirements_db: boolean
  jobs_db: boolean
}

/** Row counts of the master workbook, which matching checks before the library. */
export interface MasterDatabaseStats {
  /** False when the workbook is missing or unreadable; the counts are then zero. */
  available: boolean
  total_requirements: number
  requirements_with_responses: number
  requirements_without_responses: number
  unique_deviation_ids: number
}

export interface DocumentSummary {
  id: number
  name: string
  requirement_count: number
}

export interface RequirementComment {
  text: string
  author: string
  type: string | null
}

export interface Requirement {
  id: number
  text: string
  category: string
  priority: string
  comments: RequirementComment[]
}

export interface Job {
  id: number
  queue: string
  task: string
  document_id: number | null
  document_name: string | null
  mode: Mode | null
  status: JobStatus
  stage: string | null
  done: number
  total: number
  error: string | null
}

export interface UploadAccepted {
  /** Null for a new file: the id exists only once the job has stored the rows. */
  document_id: number | null
  /** Null when there was nothing to do (already stored, `store` mode). */
  job_id: number | null
  existing: boolean
  message: string | null
}

export interface JobCreated {
  job_id: number
}

// ---- Job results. Which one you get depends on the job. ---------------------

export type MatchLayer = 'master' | 'historical' | 'none'

export interface MatchRow {
  requirement: string
  /** The stored requirement's id, which a response is saved against. Null for old results. */
  requirement_id: number | null
  category: string
  priority: string
  layer: MatchLayer
  accepted: boolean
  matched_requirement: string
  match_source: string
  /** The master response, or the matched row's comments. */
  comments: string
  similarity: number
  match_type: string
  deviation_id: string | null
  error: string | null
}

export interface MatchCounts {
  total: number
  deviation: number
  historical: number
  no_match: number
}

export interface DocumentRef {
  id: number | null
  name: string
}

/** Result of a match job. */
export interface MatchResult {
  document: DocumentRef
  counts: MatchCounts
  deviation: MatchRow[]
  historical: MatchRow[]
  no_match: MatchRow[]
}

/** Result of an upload job in `match` or `store` mode. */
export interface IngestResult {
  mode: 'match' | 'store'
  document: DocumentRef
  extracted: number
  added: number
  skipped: number
  with_comments: number
  total_comments: number
  by_category: Record<string, number>
  by_priority: Record<string, number>
  /** Present in `match` mode: follow this job for the three tables. */
  match_job_id?: number
}

export interface CommentedRequirement {
  requirement_text: string
  comments: { comment_text: string; author: string; comment_type: string }[]
}

/** Result of an upload job in `comments` mode. */
export interface CommentsResult {
  mode: 'comments'
  document: DocumentRef
  commented_requirements: CommentedRequirement[]
  total_comments: number
  authors: string[]
}

export type JobResult = MatchResult | IngestResult | CommentsResult

export function isMatchResult(result: JobResult): result is MatchResult {
  return 'counts' in result
}

export function isCommentsResult(result: JobResult): result is CommentsResult {
  return 'commented_requirements' in result
}

export function isIngestResult(result: JobResult): result is IngestResult {
  return 'extracted' in result
}

export function isTerminal(status: JobStatus): boolean {
  return status === 'succeeded' || status === 'failed' || status === 'cancelled'
}

// ---- Reviewer responses ------------------------------------------------------

export interface ReviewerResponse {
  requirement_id: number
  document_id: number
  text: string
  /** A self-declared display name; there is no login. */
  author: string | null
  /** Starts at 1; bumped by every save. Saving needs the version you were looking at. */
  version: number
  updated_at: string | null
}

/** One saved version of a response. The history keeps every one, newest first. */
export interface ResponseVersion {
  requirement_id: number
  version: number
  text: string
  author: string | null
  saved_at: string
}

/** What the live socket sends. `resync` means events may have been missed: refetch. */
export type LiveEvent =
  { type: 'response_saved'; document_id: number; response: ReviewerResponse } | { type: 'resync' }

export type LiveStatus = 'connecting' | 'live' | 'reconnecting'
