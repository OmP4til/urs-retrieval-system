// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import type { SaveFeedbackOptions } from '@/api'
import { makeRow } from '@/test/fixtures'

import { useFeedback } from './useFeedback'

const api = vi.hoisted(() => ({ listFeedback: vi.fn(), saveFeedback: vi.fn() }))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  listFeedback: api.listFeedback,
  saveFeedback: api.saveFeedback,
}))

const row = (id: number) =>
  makeRow({ requirement_id: id, layer: 'historical', matched_requirement: `match ${id}` })
const [a, b] = [row(1), row(2)]

/** Each save waits here until the test lets it finish or fail, in the order they were sent. */
let saves: { sent: string[]; finish: () => void; fail: () => void }[]

async function setup() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  )
  const { result } = renderHook(() => useFeedback(5), { wrapper })
  await waitFor(() => expect(result.current.canJudge).toBe(true))
  return result
}

beforeEach(() => {
  saves = []
  api.listFeedback.mockReset().mockResolvedValue([])
  api.saveFeedback.mockReset().mockImplementation(
    ({ items }: SaveFeedbackOptions) =>
      new Promise((resolve, reject) => {
        saves.push({
          sent: items.map((item) => `${item.requirement_id} ${item.verdict}`),
          finish: () => resolve([]),
          fail: () => reject(new Error('The database is down.')),
        })
      }),
  )
})

describe('saving several verdicts', () => {
  it('shows each at once, and one that fails takes away only itself', async () => {
    const feedback = await setup()
    act(() => void feedback.current.mark([a], 'correct'))
    act(() => void feedback.current.mark([b], 'incorrect'))
    expect(feedback.current.get(a)).toBe('correct')
    expect(feedback.current.get(b)).toBe('incorrect')

    await waitFor(() => expect(saves).toHaveLength(1))
    act(() => saves[0]?.fail())
    await waitFor(() => expect(feedback.current.error).toBe('The database is down.'))
    expect(feedback.current.get(a)).toBeUndefined()
    expect(feedback.current.get(b)).toBe('incorrect')

    await waitFor(() => expect(saves).toHaveLength(2))
    act(() => saves[1]?.finish())
    await waitFor(() => expect(feedback.current.savedCount).toBe(1))
    expect(feedback.current.get(b)).toBe('incorrect')
  })

  it('sends them in order, so the last word on a match is the one kept', async () => {
    const feedback = await setup()
    act(() => void feedback.current.mark([a], 'correct'))
    act(() => void feedback.current.mark([a], 'incorrect'))
    await waitFor(() => expect(saves).toHaveLength(1))
    expect(feedback.current.get(a)).toBe('incorrect')

    act(() => saves[0]?.finish())
    await waitFor(() => expect(saves).toHaveLength(2))
    expect(saves.map((save) => save.sent)).toEqual([['1 correct'], ['1 incorrect']])
    act(() => saves[1]?.finish())
    await waitFor(() => expect(feedback.current.savedCount).toBe(2))
    expect(feedback.current.get(a)).toBe('incorrect')
  })

  it('goes back to the verdict already stored when a change to it fails', async () => {
    api.listFeedback.mockResolvedValue([
      {
        requirement_id: 1,
        matched_requirement: 'match 1',
        verdict: 'correct',
        layer: 'historical',
        author: 'Asha',
        created_at: null,
      },
    ])
    const feedback = await setup()
    act(() => void feedback.current.mark([a], 'cleared'))
    expect(feedback.current.get(a)).toBeUndefined()

    await waitFor(() => expect(saves).toHaveLength(1))
    act(() => saves[0]?.fail())
    await waitFor(() => expect(feedback.current.get(a)).toBe('correct'))
  })
})
