import { API_PREFIX, request } from './client'
import type {
  CustomerSuggestion,
  DocumentSummary,
  JobCreated,
  Mode,
  Requirement,
  UploadAccepted,
} from './types'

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

/** Where a picture of the document's Word file is served, for an `<img>`. */
export function pictureUrl(documentId: number, key: string): string {
  return `${API_PREFIX}/documents/${documentId}/pictures/${encodeURIComponent(key)}`
}

export function matchDocument(documentId: number): Promise<JobCreated> {
  return request<JobCreated>(`/documents/${documentId}/match`, { method: 'POST' })
}

export interface UploadOptions {
  file: File
  mode: Mode
  force: boolean
  /** Who the URS is from and what machines it asks for. */
  customer?: string
  machineTypes?: readonly string[]
}

/** The customer a Word file says it is for, or null. Nothing is stored. */
export async function suggestCustomer(file: File): Promise<string | null> {
  const form = new FormData()
  form.append('file', file)
  const { customer } = await request<CustomerSuggestion>('/documents/customer', {
    method: 'POST',
    body: form,
  })
  return customer
}

export function uploadDocument({
  file,
  mode,
  force,
  customer,
  machineTypes = [],
}: UploadOptions): Promise<UploadAccepted> {
  const form = new FormData()
  form.append('file', file)
  form.append('mode', mode)
  form.append('force', String(force))
  if (customer) form.append('customer', customer)
  for (const type of machineTypes) form.append('machine_types', type)
  return request<UploadAccepted>('/documents', { method: 'POST', body: form })
}
