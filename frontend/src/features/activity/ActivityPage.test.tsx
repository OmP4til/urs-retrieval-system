// @vitest-environment jsdom
import { screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import type { JobListItem } from '@/api'
import { renderWithProviders } from '@/test/render'

import { ActivityPage } from './ActivityPage'

const api = vi.hoisted(() => ({ listJobs: vi.fn(), listDocuments: vi.fn() }))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  listJobs: api.listJobs,
  listDocuments: api.listDocuments,
}))

afterEach(() => {
  api.listJobs.mockReset()
  api.listDocuments.mockReset()
})

function job(overrides: Partial<JobListItem>): JobListItem {
  return {
    id: 1,
    queue: 'extract',
    task: 'process_document',
    document_id: null,
    document_name: null,
    mode: 'match',
    status: 'succeeded',
    stage: null,
    done: 0,
    total: 0,
    error: null,
    created_at: '2026-12-11T10:44:41+05:30',
    ...overrides,
  }
}

const JOBS = [
  job({ id: 6, task: 'match_document', mode: null, document_id: 6032, queue: 'match' }),
  job({ id: 3, document_name: 'Customer URS Zydus_SetD_1.docx' }),
]

describe('the recent activity page', () => {
  it('lists each upload and match with its document, status and a way to open it', async () => {
    api.listJobs.mockResolvedValue(JOBS)
    api.listDocuments.mockResolvedValue([
      { id: 6032, name: 'Customer URS Zydus_SetD_1.docx', requirement_count: 1134 },
    ])
    renderWithProviders(<ActivityPage />, { route: '/activity' })

    const rows = await screen.findAllByRole('row')
    // Header row, then newest first.
    expect(within(rows[1]!).getByText('Match')).toBeTruthy()
    expect(await within(rows[1]!).findByText('Customer URS Zydus_SetD_1.docx')).toBeTruthy()
    expect(within(rows[2]!).getByText('Upload and match')).toBeTruthy()

    const open = screen.getAllByRole('link', { name: /^Open/ })
    expect(open.map((link) => link.getAttribute('href'))).toEqual(['/jobs/6', '/jobs/3'])
    expect(screen.getAllByText('Done')).toHaveLength(2)
  })

  it('names a match by its number while the document list is unavailable', async () => {
    api.listJobs.mockResolvedValue([JOBS[0]])
    api.listDocuments.mockRejectedValue(new Error('down'))
    renderWithProviders(<ActivityPage />, { route: '/activity' })

    expect(await screen.findByText('Document #6032')).toBeTruthy()
  })

  it('says so when nothing has run yet', async () => {
    api.listJobs.mockResolvedValue([])
    api.listDocuments.mockResolvedValue([])
    renderWithProviders(<ActivityPage />, { route: '/activity' })

    expect(await screen.findByText('Nothing has been uploaded or matched yet')).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Upload a document' })).toBeTruthy()
  })

  it('shows the error and offers to try again when the list cannot be loaded', async () => {
    api.listJobs.mockRejectedValue(new Error('The server is down'))
    api.listDocuments.mockResolvedValue([])
    renderWithProviders(<ActivityPage />, { route: '/activity' })

    expect(await screen.findByText('Could not load the recent activity')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy()
  })
})
