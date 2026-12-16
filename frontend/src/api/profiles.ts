import { request } from './client'
import type { DocumentProfile, ProfileOptions } from './types'

/** The customers on file and the machine types to choose from. */
export function getProfileOptions(): Promise<ProfileOptions> {
  return request<ProfileOptions>('/profile-options')
}

export function saveDocumentProfile({
  documentId,
  customer,
  machine_types,
}: DocumentProfile & { documentId: number }): Promise<DocumentProfile> {
  return request<DocumentProfile>(`/documents/${documentId}/profile`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ customer, machine_types }),
  })
}
