// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import type { ResponseVersion, ReviewerResponse } from '@/api'

import { ResponseCell } from './ResponseCell'

// Real timers here: these tests fetch data, which fake timers make awkward. The debounce
// and conflict behaviour are covered in ResponseCell.test.tsx.
const api = vi.hoisted(() => ({ getResponseHistory: vi.fn() }))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  getResponseHistory: api.getResponseHistory,
}))

const stored: ReviewerResponse = {
  requirement_id: 7,
  document_id: 5,
  text: "Ben's overwrite",
  author: 'Ben',
  version: 2,
  updated_at: '2026-12-10T09:05:00+00:00',
}

const HISTORY: ResponseVersion[] = [
  {
    requirement_id: 7,
    version: 2,
    text: "Ben's overwrite",
    author: 'Ben',
    saved_at: '2026-12-10T09:05:00+00:00',
  },
  {
    requirement_id: 7,
    version: 1,
    text: "Asha's answer",
    author: 'Asha',
    saved_at: '2026-12-10T09:00:00+00:00',
  },
]

type Props = Parameters<typeof ResponseCell>[0]

function setup(overrides: Partial<Props> = {}) {
  const onSave = vi.fn<Props['onSave']>()
  onSave.mockImplementation((requirementId, text, basedOnVersion) =>
    Promise.resolve({
      ...stored,
      requirement_id: requirementId,
      text,
      version: basedOnVersion + 1,
    }),
  )
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const props: Props = {
    requirementId: 7,
    label: 'Response for: Inlet air',
    defaultText: '',
    saved: stored,
    canSave: true,
    onSave,
    ...overrides,
  }
  render(
    <QueryClientProvider client={queryClient}>
      <ResponseCell {...props} />
    </QueryClientProvider>,
  )
  return { onSave, user: userEvent.setup() }
}

beforeEach(() => {
  api.getResponseHistory.mockReset().mockResolvedValue(HISTORY)
})

describe('the history button', () => {
  it('is absent until something has been saved', () => {
    setup({ saved: undefined })
    expect(screen.queryByRole('button', { name: 'History' })).toBeNull()
  })

  it('opens and closes the history', async () => {
    const { user } = setup()
    const button = screen.getByRole('button', { name: 'History' })
    expect(button).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('region', { name: 'Response history' })).toBeNull()

    await user.click(button)
    expect(await screen.findByRole('region', { name: 'Response history' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Hide history' })).toHaveAttribute(
      'aria-expanded',
      'true',
    )

    await user.click(screen.getByRole('button', { name: 'Hide history' }))
    expect(screen.queryByRole('region', { name: 'Response history' })).toBeNull()
  })

  it('loads the history of this document’s requirement', async () => {
    const { user } = setup()
    await user.click(screen.getByRole('button', { name: 'History' }))
    await screen.findByRole('list')
    expect(api.getResponseHistory).toHaveBeenCalledWith(5, 7)
  })
})

describe('restoring a version', () => {
  it('saves the old text as a new version on top of the current one', async () => {
    const { user, onSave } = setup()
    await user.click(screen.getByRole('button', { name: 'History' }))
    const asha = (await screen.findAllByRole('listitem')).find((li) =>
      li.textContent?.includes("Asha's answer"),
    )!

    await user.click(within(asha).getByRole('button', { name: 'Restore this version' }))

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave).toHaveBeenCalledWith(7, "Asha's answer", 2) // on top of version 2
  })

  it('does nothing if the current version is somehow restored', async () => {
    const { user, onSave } = setup({ saved: { ...stored, text: "Asha's answer", version: 2 } })
    await user.click(screen.getByRole('button', { name: 'History' }))
    const asha = (await screen.findAllByRole('listitem')).find((li) =>
      li.textContent?.includes("Asha's answer"),
    )!
    await user.click(within(asha).getByRole('button', { name: 'Restore this version' }))
    expect(onSave).not.toHaveBeenCalled() // same text as stored: nothing to save
  })

  it('cannot restore while editing is switched off', async () => {
    const { user, onSave } = setup({ canSave: false })
    await user.click(screen.getByRole('button', { name: 'History' }))
    const asha = (await screen.findAllByRole('listitem')).find((li) =>
      li.textContent?.includes("Asha's answer"),
    )!
    expect(within(asha).getByRole('button', { name: 'Restore this version' })).toBeDisabled()
    expect(onSave).not.toHaveBeenCalled()
  })
})
