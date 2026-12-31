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
  /** Who the URS is from, if anyone has said. */
  customer?: string | null
  machine_types?: string[]
}

export interface DocumentProfile {
  customer: string | null
  machine_types: string[]
}

export interface ProfileOptions {
  customers: string[]
  machine_types: string[]
}

/** The customer a file says it is for; null when it does not say. */
export interface CustomerSuggestion {
  customer: string | null
}

/** Pictures of a document's Word file that a text came from or goes with. */
export interface PictureRef {
  document_id: number
  keys: string[]
  /** The text was read from them, which can go wrong, so a person has to check it. */
  read: boolean
}

export interface RequirementComment {
  text: string
  author: string
  type: string | null
  picture?: PictureRef | null
}

export interface Requirement {
  id: number
  text: string
  category: string
  priority: string
  comments: RequirementComment[]
  picture?: PictureRef | null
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

/** A job as listed on the activity page: the same, plus when it was queued. */
export interface JobListItem extends Job {
  created_at: string | null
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
  /**
   * Set when a reviewer's earlier verdict decided this row: `confirmed` (this very requirement
   * and match were confirmed) or `learned` (a near-identical requirement was). Absent in results
   * made before verdicts existed.
   */
  feedback?: 'confirmed' | 'learned' | null
  /** Whose document a historical match came from, when known. Absent in older results. */
  match_customer?: string | null
  same_customer?: boolean
  same_machine?: boolean
  /** The pictures behind the three texts, if any. Absent in older results. */
  requirement_picture?: PictureRef | null
  matched_picture?: PictureRef | null
  comment_picture?: PictureRef | null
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

/** How reviewers' verdicts shaped a match run. Absent when none were consulted. */
export interface LearningInfo {
  verdicts: number
  /** Requirements answered by the very match a reviewer confirmed. */
  confirmed: number
  /** Requirements answered by a confirmation made on a near-identical requirement. */
  inherited: number
  /** Requirements whose best candidate was dropped because a reviewer marked it wrong. */
  candidates_excluded: number
  historical_threshold: {
    value: number
    base: number
    /** True when the value was learned from verdicts rather than taken from the settings. */
    learned: boolean
  }
}

/** Whose earlier work was looked at first. Absent when the document had no details. */
export interface PreferenceInfo {
  customer: string | null
  machine_types: string[]
  /** Other documents from the same customer, and about the same kind of machine. */
  customer_documents: number
  machine_documents: number
  /** Requirements matched from the same customer's documents. */
  from_customer: number
}

/** Result of a match job. */
export interface MatchResult {
  document: DocumentRef
  counts: MatchCounts
  deviation: MatchRow[]
  historical: MatchRow[]
  no_match: MatchRow[]
  learning?: LearningInfo
  preference?: PreferenceInfo
}

/** Result of an upload job in `match` or `store` mode. */
export interface IngestResult {
  mode: 'match' | 'store'
  document: DocumentRef
  extracted: number
  added: number
  skipped: number
  /** Of the skipped ones, those whose comments or pictures were brought up to date. */
  updated?: number
  with_comments: number
  total_comments: number
  by_category: Record<string, number>
  by_priority: Record<string, number>
  /** Answers in a deviation list left out because they name their requirement only by number. */
  answers_without_wording?: number
  /** Requirements that were read from a picture, or have such a comment. */
  read_from_pictures?: number
  /** Pictures nothing could be read from. */
  unread_pictures?: number
  /** Word comments that could not be placed on one requirement: the line each is on, and its text. */
  unplaced_comments?: { on: string; comment: string }[]
  /** Present in `match` mode: follow this job for the three tables. */
  match_job_id?: number
}

export interface CommentedRequirement {
  requirement_text: string
  comments: {
    comment_text: string
    author: string
    comment_type: string
    from_picture?: boolean
  }[]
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

// ---- Signing in --------------------------------------------------------------

export interface SignedInUser {
  email: string
  name: string
}

export interface Session {
  user: SignedInUser | null
  /** Accounts must have an address at this domain. */
  email_domain: string
}

// ---- Reviewer responses ------------------------------------------------------

export interface ReviewerResponse {
  requirement_id: number
  document_id: number
  text: string
  /** The name on the account that saved it. Null on answers from before there were accounts. */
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

// ---- Reviewer verdicts on matches ---------------------------------------------

export type VerdictKind = 'correct' | 'incorrect'

/** A reviewer's current verdict on one requirement's match. */
export interface FeedbackVerdict {
  requirement_id: number
  matched_requirement: string
  verdict: VerdictKind
  layer: 'master' | 'historical'
  author: string | null
  created_at: string | null
}

/** One verdict to save. `cleared` withdraws an earlier one. */
export interface FeedbackItem {
  requirement_id: number
  verdict: VerdictKind | 'cleared'
  layer: 'master' | 'historical'
  matched_requirement: string
  match_source?: string
  deviation_id?: string
  comments?: string
  similarity?: number
}

/** What the live socket sends. `resync` means events may have been missed: refetch. */
export type LiveEvent =
  { type: 'response_saved'; document_id: number; response: ReviewerResponse } | { type: 'resync' }

export type LiveStatus = 'connecting' | 'live' | 'reconnecting'

/** Where a response goes in the customer's Word file. */
export type WordExportStyle = 'auto' | 'comments'

/** A response that cannot be placed in the file, and the requirement it was written for. */
export interface UnplacedResponse {
  requirement_id: number
  text: string
  reason: string
}

/** What downloading the document with its responses written in would do. Mirrors `WordExport`. */
export interface WordExport {
  available: boolean
  message: string | null
  responses: number
  in_column: number
  columns: string[]
  as_comments: number
  already_there: number
  unplaced: UnplacedResponse[]
}
