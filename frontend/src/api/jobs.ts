import { API_PREFIX, request } from './client'
import type { Health, Job, JobResult } from './types'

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
