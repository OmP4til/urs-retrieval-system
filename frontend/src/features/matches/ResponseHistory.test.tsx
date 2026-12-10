// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import type { ResponseVersion } from '@/api'

import { ResponseHistory } from './ResponseHistory'

const api = vi.hoisted(() => ({ getResponseHistory: vi.fn() }))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  getResponseHistory: api.getResponseHistory,
}))

const at = (minutes: number, seconds = 0) =>
  new Date(Date.UTC(2026, 11, 10, 9, minutes, seconds)).toISOString()

const version = (
  n: number,
  author: string | null,
  saved: string,
  text: string,
): ResponseVersion => ({
  requirement_id: 7,
  version: n,
  text,
  author,
  saved_at: saved,
})

// Newest first, as the server returns it. Asha wrote v1; Ben overwrote it; Asha then
// rewrote it in two quick saves (v3, v4), which the panel folds into one entry.
const HISTORY: ResponseVersion[] = [
  version(4, 'Asha', at(10, 30), 'Asha: final wording'),
  version(3, 'Asha', at(10, 0), 'Asha: wording in progress'),
  version(2, 'Ben', at(5), "Ben's overwrite"),
  version(1, 'Asha', at(0), "Asha's first answer"),
]

beforeEach(() => {
  api.getResponseHistory.mockReset().mockResolvedValue(HISTORY)
})

function renderPanel(overrides: Partial<Parameters<typeof ResponseHistory>[0]> = {}) {
  const onRestore = vi.fn()
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={queryClient}>
      <ResponseHistory
        documentId={5}
        requirementId={7}
        currentVersion={4}
        canRestore
        onRestore={onRestore}
        {...overrides}
      />
    </QueryClientProvider>,
  )
  return { onRestore, entries: () => within(screen.getByRole('list')).getAllByRole('listitem') }
}

describe('ResponseHistory', () => {
  it('asks the server for this requirement’s history', async () => {
    renderPanel()
    await screen.findByRole('list')
    expect(api.getResponseHistory).toHaveBeenCalledWith(5, 7)
  })

  it('shows a loading state first', () => {
    api.getResponseHistory.mockReturnValue(new Promise(() => undefined))
    renderPanel()
    expect(screen.getByText(/Loading history/)).toBeInTheDocument()
  })

  it('lists who wrote each version, newest first, folding a burst of saves into one entry', async () => {
    const { entries } = renderPanel()
    await screen.findByRole('list')

    const items = entries()
    expect(items).toHaveLength(3) // four versions, three entries
    expect(items[0]).toHaveTextContent('Asha')
    expect(items[0]).toHaveTextContent('Asha: final wording')
    expect(items[0]).toHaveTextContent('2 saves')
    expect(items[1]).toHaveTextContent('Ben')
    expect(items[1]).toHaveTextContent("Ben's overwrite")
    expect(items[2]).toHaveTextContent("Asha's first answer")
  })

  it('keeps the overwritten answer visible: that is the point of the panel', async () => {
    renderPanel()
    expect(await screen.findByText("Asha's first answer")).toBeInTheDocument()
  })

  it('marks the stored version as current and offers no restore for it', async () => {
    const { entries } = renderPanel()
    await screen.findByRole('list')
    const [newest] = entries()
    expect(within(newest!).getByText('Current')).toBeInTheDocument()
    expect(within(newest!).queryByRole('button')).toBeNull()
  })

  it('restores the text of the version it is clicked on', async () => {
    const user = userEvent.setup()
    const { entries, onRestore } = renderPanel()
    await screen.findByRole('list')

    await user.click(within(entries()[2]!).getByRole('button', { name: 'Restore this version' }))

    expect(onRestore).toHaveBeenCalledTimes(1)
    expect(onRestore).toHaveBeenCalledWith("Asha's first answer")
  })

  it('lists every save on request, each with its version number', async () => {
    const user = userEvent.setup()
    const { entries } = renderPanel()
    await screen.findByRole('list')

    await user.click(screen.getByRole('checkbox', { name: 'Show every save' }))

    const items = entries()
    expect(items).toHaveLength(4)
    expect(items[1]).toHaveTextContent('version 3')
    expect(items[1]).toHaveTextContent('Asha: wording in progress')
  })

  it('switches restoring off when editing is off', async () => {
    const { entries } = renderPanel({ canRestore: false })
    await screen.findByRole('list')
    for (const item of entries().slice(1)) {
      expect(within(item).getByRole('button', { name: 'Restore this version' })).toBeDisabled()
    }
  })

  it('shows an emptied version as "(empty)" rather than a blank', async () => {
    api.getResponseHistory.mockResolvedValue([
      version(2, 'Asha', at(5), ''),
      version(1, 'Asha', at(0), 'x'),
    ])
    renderPanel({ currentVersion: 2 })
    expect(await screen.findByText('(empty)')).toBeInTheDocument()
  })

  it('says so when a response has no saved versions', async () => {
    api.getResponseHistory.mockResolvedValue([])
    renderPanel()
    expect(await screen.findByText('No saved versions yet.')).toBeInTheDocument()
  })

  it('names an author-less version "Someone" and never folds it into another', async () => {
    api.getResponseHistory.mockResolvedValue([
      version(2, null, at(1), 'anonymous two'),
      version(1, null, at(0), 'anonymous one'),
    ])
    const { entries } = renderPanel({ currentVersion: 2 })
    await screen.findByRole('list')
    expect(entries()).toHaveLength(2)
    expect(entries()[0]).toHaveTextContent('Someone')
  })

  it('reports a failure to load, with a retry', async () => {
    const user = userEvent.setup()
    api.getResponseHistory.mockRejectedValueOnce(new Error('Cannot reach the server'))
    renderPanel()

    expect(await screen.findByRole('alert')).toHaveTextContent('Could not load the history')
    await user.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByRole('list')).toBeInTheDocument()
  })
})
