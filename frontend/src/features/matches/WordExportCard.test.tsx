// @vitest-environment jsdom
import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import type { WordExport } from '@/api'
import { renderWithProviders } from '@/test/render'

import { WordExportCard } from './WordExportCard'

const api = vi.hoisted(() => ({ getWordExport: vi.fn() }))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  getWordExport: api.getWordExport,
}))

const PLAN: WordExport = {
  available: true,
  message: null,
  responses: 5,
  in_column: 3,
  columns: ['Vendor Remarks'],
  as_comments: 2,
  already_there: 0,
  unplaced: [],
}

afterEach(() => api.getWordExport.mockReset())

async function openCard() {
  const user = userEvent.setup()
  renderWithProviders(<WordExportCard documentId={7} />)
  await user.click(screen.getByText(/Download the Word file with your responses/))
  return user
}

describe('WordExportCard', () => {
  it('asks nothing of the server until it is opened', () => {
    renderWithProviders(<WordExportCard documentId={7} />)
    expect(api.getWordExport).not.toHaveBeenCalled()
  })

  it('says where the responses will go, then links to the file', async () => {
    api.getWordExport.mockResolvedValue(PLAN)
    await openCard()

    expect(
      await screen.findByText(/3 responses into the “Vendor Remarks” column/),
    ).toBeInTheDocument()
    expect(screen.getByText(/2 responses as Word comments/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Download the Word file' })).toHaveAttribute(
      'href',
      '/api/documents/7/word-export/file?style=auto',
    )
  })

  it('switches the link to comments only when asked', async () => {
    api.getWordExport.mockResolvedValue(PLAN)
    const user = await openCard()
    await screen.findByRole('link', { name: 'Download the Word file' })

    await user.click(screen.getByLabelText(/Always as Word comments/))

    expect(await screen.findByRole('link', { name: 'Download the Word file' })).toHaveAttribute(
      'href',
      '/api/documents/7/word-export/file?style=comments',
    )
    expect(api.getWordExport).toHaveBeenLastCalledWith(7, 'comments')
  })

  it('lists the responses that could not be placed, and leaves them out of the promise', async () => {
    api.getWordExport.mockResolvedValue({
      ...PLAN,
      responses: 1,
      in_column: 0,
      as_comments: 0,
      columns: [],
      unplaced: [{ requirement_id: 8, text: 'The panel shall be outside the room.', reason: 'x' }],
    })
    await openCard()

    expect(await screen.findByText('The panel shall be outside the room.')).toBeInTheDocument()
    expect(screen.getByText(/could not be found in the Word file/)).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Download the Word file' })).not.toBeInTheDocument()
  })

  it('explains what to do when the original file was not kept', async () => {
    api.getWordExport.mockResolvedValue({
      ...PLAN,
      available: false,
      message: 'The original Word file was not kept. Upload it again.',
    })
    await openCard()

    expect(await screen.findByText(/was not kept/)).toBeInTheDocument()
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
  })

  it('asks for responses first when there are none yet', async () => {
    api.getWordExport.mockResolvedValue({ ...PLAN, responses: 0, in_column: 0, as_comments: 0 })
    await openCard()

    expect(await screen.findByText(/No responses are saved yet/)).toBeInTheDocument()
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
  })
})
