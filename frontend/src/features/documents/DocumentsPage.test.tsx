// @vitest-environment jsdom
import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '@/api'
import type * as Api from '@/api'
import { renderWithProviders } from '@/test/render'

import { DocumentsPage } from './DocumentsPage'

const api = vi.hoisted(() => ({ listDocuments: vi.fn(), getMasterDatabase: vi.fn() }))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  listDocuments: api.listDocuments,
  getMasterDatabase: api.getMasterDatabase,
}))

const MASTER = {
  available: true,
  total_requirements: 233,
  requirements_with_responses: 230,
  requirements_without_responses: 3,
  unique_deviation_ids: 233,
}

const DOCS = [
  { id: 6027, name: 'SharePoint_Dual_Collection_Proposal.docx', requirement_count: 5 },
  { id: 5444, name: 'Novugen_URS IGL (1).docx', requirement_count: 365 },
  { id: 5113, name: 'URS Coating Machine Rev 1 - GLATT comments.docx', requirement_count: 331 },
]

beforeEach(() => api.getMasterDatabase.mockResolvedValue(MASTER))

afterEach(() => {
  api.listDocuments.mockReset()
  api.getMasterDatabase.mockReset()
})

describe('DocumentsPage', () => {
  it('lists every document with its requirement count, each linking to its page', async () => {
    api.listDocuments.mockResolvedValue(DOCS)
    renderWithProviders(<DocumentsPage />)

    const link = await screen.findByRole('link', { name: 'Novugen_URS IGL (1).docx' })
    expect(link).toHaveAttribute('href', '/documents/5444')
    expect(screen.getByText('365')).toBeInTheDocument()
    expect(screen.getByText('3 documents · 701 requirements')).toBeInTheDocument()
  })

  it('filters by name as the user types', async () => {
    const user = userEvent.setup()
    api.listDocuments.mockResolvedValue(DOCS)
    renderWithProviders(<DocumentsPage />)
    await screen.findByRole('link', { name: /Novugen/ })

    await user.type(screen.getByRole('searchbox', { name: 'Search documents by name' }), 'glatt')

    expect(screen.getAllByRole('link')).toHaveLength(1)
    expect(screen.getByRole('link', { name: /GLATT/ })).toBeInTheDocument()
  })

  it('says so when nothing matches the search', async () => {
    const user = userEvent.setup()
    api.listDocuments.mockResolvedValue(DOCS)
    renderWithProviders(<DocumentsPage />)
    await screen.findByRole('link', { name: /Novugen/ })

    await user.type(screen.getByRole('searchbox'), 'zzz')
    expect(screen.getByText('No document matches that search')).toBeInTheDocument()
  })

  it('invites an upload when the library is empty', async () => {
    api.listDocuments.mockResolvedValue([])
    renderWithProviders(<DocumentsPage />)
    expect(await screen.findByText('No documents yet')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Upload one' })).toHaveAttribute('href', '/')
  })

  it('shows the server’s problem, with a way to try again', async () => {
    api.listDocuments.mockRejectedValue(
      new ApiError(0, 'Cannot reach the server. Is the API running?'),
    )
    renderWithProviders(<DocumentsPage />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Cannot reach the server')
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument()
  })
})
