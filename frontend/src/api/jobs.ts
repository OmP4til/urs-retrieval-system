import { API_PREFIX, request } from './client'
import type { Health, Job, JobListItem, JobResult } from './types'

/** How many recent jobs the activity list and a document's "last result" look through. */
export const JOB_LIST_LIMIT = 100

/** Uploads and matches, newest first. */
export function listJobs(): Promise<JobListItem[]> {
  return request<JobListItem[]>(`/jobs?limit=${JOB_LIST_LIMIT}`)
}

export function getJob(jobId: number): Promise<Job> {
  return request<Job>(`/jobs/${jobId}`)
}

export function getJobResult(jobId: number): Promise<JobResult> {
  return request<JobResult>(`/jobs/${jobId}/result`)
}

export function getHealth(): Promise<Health> {
  return request<Health>('/health')
}

/** URL of a job's server-sent event stream. */
export function jobEventsUrl(jobId: number): string {
  return `${API_PREFIX}/jobs/${jobId}/events`
}
