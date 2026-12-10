// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import { ResponseConflict, type LiveHandlers, type ReviewerResponse } from '@/api'

import { upsertResponse, useResponses } from './useResponses'

const api = vi.hoisted(() => ({
  listResponses: vi.fn(),
  saveResponse: vi.fn(),
  openLiveUpdates: vi.fn(),
}))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  listResponses: api.listResponses,
  saveResponse: api.saveResponse,
  openLiveUpdates: api.openLiveUpdates,
}))

const response = (
  requirementId: number,
  version: number,
  text = `v${version}`,
): ReviewerResponse => ({
  requirement_id: requirementId,
  document_id: 5,
  text,
  author: 'Asha',
  version,
  updated_at: null,
})

let live: LiveHandlers
const stopLive = vi.fn()

function setup(documentId: number | null = 5, author = 'Asha') {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  )
  const hook = renderHook(() => useResponses(documentId, author), { wrapper })
  return { ...hook, queryClient }
}

beforeEach(() => {
  api.listResponses.mockReset().mockResolvedValue([response(7, 1), response(8, 2)])
  api.saveResponse.mockReset()
  stopLive.mockReset()
  api.openLiveUpdates.mockReset().mockImplementation((_id: number, handlers: LiveHandlers) => {
    live = handlers
    return stopLive
  })
})

describe('upsertResponse', () => {
  it('adds a response that is not there yet', () => {
    expect(
      upsertResponse([response(7, 1)], response(8, 1))
        .map((r) => r.requirement_id)
        .sort(),
    ).toEqual([7, 8])
  })

  it('replaces an older version with a newer one', () => {
    const result = upsertResponse([response(7, 1)], response(7, 2, 'newer'))
    expect(result).toHaveLength(1)
    expect(result[0]?.text).toBe('newer')
  })

  it('keeps what it has when the incoming version is not newer, whichever order they arrive in', () => {
    const kept = upsertResponse([response(7, 3, 'current')], response(7, 2, 'late'))
    expect(kept[0]?.text).toBe('current')
    expect(upsertResponse([response(7, 3, 'current')], response(7, 3, 'same'))[0]?.text).toBe(
      'current',
    )
  })

  it('does not change its input', () => {
    const list = [response(7, 1)]
    upsertResponse(list, response(7, 2))
    expect(list[0]?.version).toBe(1)
  })
})

describe('useResponses', () => {
  it('cannot save until the existing responses have loaded', async () => {
    const { result } = setup()
    expect(result.current.canSave).toBe(false)
    await waitFor(() => expect(result.current.canSave).toBe(true))
  })

  it('looks a response up by requirement id', async () => {
    const { result } = setup()
    await waitFor(() => expect(result.current.canSave).toBe(true))
    expect(result.current.get(7)?.text).toBe('v1')
    expect(result.current.get(99)).toBeUndefined()
    expect(result.current.get(null)).toBeUndefined()
  })

  it('opens the live socket for the document, and closes it when done', () => {
    const { unmount } = setup(5)
    expect(api.openLiveUpdates).toHaveBeenCalledWith(5, expect.any(Object))
    unmount()
    expect(stopLive).toHaveBeenCalledTimes(1)
  })

  it('shows another reviewer’s save as soon as it is pushed', async () => {
    const { result } = setup()
    await waitFor(() => expect(result.current.canSave).toBe(true))

    act(() =>
      live.onEvent({
        type: 'response_saved',
        document_id: 5,
        response: response(7, 2, 'Ben’s edit'),
      }),
    )
    await waitFor(() => expect(result.current.get(7)?.text).toBe('Ben’s edit'))

    act(() =>
      live.onEvent({
        type: 'response_saved',
        document_id: 5,
        response: response(9, 1, 'brand new'),
      }),
    )
    await waitFor(() => expect(result.current.get(9)?.text).toBe('brand new'))
  })

  it('refreshes an open history when someone else saves a new version', async () => {
    const { result, queryClient } = setup()
    await waitFor(() => expect(result.current.canSave).toBe(true))
    const refresh = vi.spyOn(queryClient, 'invalidateQueries')

    act(() => live.onEvent({ type: 'response_saved', document_id: 5, response: response(7, 2) }))

    expect(refresh).toHaveBeenCalledWith({ queryKey: ['documents', 5, 'responses', 7, 'history'] })
  })

  it('refreshes the history after the reviewer’s own save', async () => {
    const { result, queryClient } = setup()
    await waitFor(() => expect(result.current.canSave).toBe(true))
    const refresh = vi.spyOn(queryClient, 'invalidateQueries')
    api.saveResponse.mockResolvedValue(response(7, 2, 'mine'))

    await act(() => result.current.save(7, 'mine', 1))

    expect(refresh).toHaveBeenCalledWith({ queryKey: ['documents', 5, 'responses', 7, 'history'] })
  })

  it('ignores a pushed save that is older than what it already has', async () => {
    const { result } = setup()
    await waitFor(() => expect(result.current.canSave).toBe(true))
    act(() =>
      live.onEvent({ type: 'response_saved', document_id: 5, response: response(8, 1, 'stale') }),
    )
    // A newer response for another requirement proves the stale event was handled first.
    act(() =>
      live.onEvent({ type: 'response_saved', document_id: 5, response: response(9, 1, 'marker') }),
    )
    await waitFor(() => expect(result.current.get(9)?.text).toBe('marker'))
    expect(result.current.get(8)?.version).toBe(2)
  })

  it('refetches everything when told events may have been missed', async () => {
    const { result } = setup()
    await waitFor(() => expect(result.current.canSave).toBe(true))
    api.listResponses.mockResolvedValue([response(7, 5, 'after the outage')])

    act(() => live.onEvent({ type: 'resync' }))

    await waitFor(() => expect(result.current.get(7)?.text).toBe('after the outage'))
    expect(api.listResponses).toHaveBeenCalledTimes(2)
  })

  it('reports the live connection’s status', () => {
    const { result } = setup()
    expect(result.current.liveStatus).toBe('connecting')
    act(() => live.onStatus('live'))
    expect(result.current.liveStatus).toBe('live')
    act(() => live.onStatus('reconnecting'))
    expect(result.current.liveStatus).toBe('reconnecting')
  })

  it('saves through the API with the author, and shows the result at once', async () => {
    const { result } = setup(5, 'Cleo')
    await waitFor(() => expect(result.current.canSave).toBe(true))
    api.saveResponse.mockResolvedValue({ ...response(7, 2, 'mine'), author: 'Cleo' })

    await act(() => result.current.save(7, 'mine', 1))

    expect(api.saveResponse).toHaveBeenCalledWith({
      documentId: 5,
      requirementId: 7,
      text: 'mine',
      basedOnVersion: 1,
      author: 'Cleo',
    })
    await waitFor(() => expect(result.current.get(7)?.text).toBe('mine'))
  })

  it('on a conflict, learns the stored version and still reports the conflict', async () => {
    const { result } = setup()
    await waitFor(() => expect(result.current.canSave).toBe(true))
    const theirs = response(7, 4, 'theirs')
    api.saveResponse.mockRejectedValue(new ResponseConflict('Ben saved first', theirs))

    await expect(act(() => result.current.save(7, 'mine', 1))).rejects.toBeInstanceOf(
      ResponseConflict,
    )

    // so "Use theirs" has something to show
    await waitFor(() => expect(result.current.get(7)?.text).toBe('theirs'))
  })

  it('passes other save failures straight through', async () => {
    const { result } = setup()
    await waitFor(() => expect(result.current.canSave).toBe(true))
    api.saveResponse.mockRejectedValue(new Error('offline'))
    await expect(act(() => result.current.save(7, 'x', 1))).rejects.toThrow('offline')
  })

  it('does nothing for results with no document to save against', () => {
    const { result } = setup(null)
    expect(api.listResponses).not.toHaveBeenCalled()
    expect(api.openLiveUpdates).not.toHaveBeenCalled()
    expect(result.current.canSave).toBe(false)
    return expect(result.current.save(7, 'x', 0)).rejects.toThrow(/no document/)
  })

  it('reports a failure to load, and can try again', async () => {
    api.listResponses.mockRejectedValueOnce(new Error('Cannot reach the server'))
    const { result } = setup()
    await waitFor(() => expect(result.current.loadError).toBe('Cannot reach the server'))
    expect(result.current.canSave).toBe(false)

    act(() => result.current.reload())
    await waitFor(() => expect(result.current.canSave).toBe(true))
    expect(result.current.loadError).toBeNull()
  })
})
