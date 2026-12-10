import { request } from './client'
import type { DocumentSummary, JobCreated, Mode, Requirement, UploadAccepted } from './types'

export function listDocuments(): Promise<DocumentSummary[]> {
  return request<DocumentSummary[]>('/documents')
}

export interface RequirementsQuery {
  onlyCommented?: boolean
  limit?: number
  offset?: number
}

export function getRequirements(
  documentId: number,
  { onlyCommented = false, limit = 100, offset = 0 }: RequirementsQuery = {},
): Promise<Requirement[]> {
  const params = new URLSearchParams({
    only_commented: String(onlyCommented),
    limit: String(limit),
    offset: String(offset),
  })
  return request<Requirement[]>(`/documents/${documentId}/requirements?${params.toString()}`)
}

export function matchDocument(documentId: number): Promise<JobCreated> {
  return request<JobCreated>(`/documents/${documentId}/match`, { method: 'POST' })
}

export interface UploadOptions {
  file: File
  mode: Mode
  force: boolean
}

export function uploadDocument({ file, mode, force }: UploadOptions): Promise<UploadAccepted> {
  const form = new FormData()
  form.append('file', file)
  form.append('mode', mode)
  form.append('force', String(force))
  return request<UploadAccepted>('/documents', { method: 'POST', body: form })
}
