import { afterEach, describe, expect, it, vi } from 'vitest'

import { getResponseHistory, listResponses, ResponseConflict, saveResponse } from './responses'
import type { ReviewerResponse } from './types'
import { ApiError } from './client'

const saved: ReviewerResponse = {
  requirement_id: 7,
  document_id: 5,
  text: 'We comply.',
  author: 'Asha',
  version: 1,
  updated_at: '2026-12-10T09:00:00+00:00',
}

function respond(status: number, body: unknown) {
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status }))
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('listResponses', () => {
  it('fetches the responses saved against a document', async () => {
    const fetchMock = respond(200, [saved])
    await expect(listResponses(5)).resolves.toEqual([saved])
    expect(fetchMock).toHaveBeenCalledWith('/api/documents/5/responses', undefined)
  })
})

describe('saveResponse', () => {
  it('PUTs the text, the version it was based on and the author as JSON', async () => {
    const fetchMock = respond(200, saved)
    await expect(
      saveResponse({
        documentId: 5,
        requirementId: 7,
        text: 'We comply.',
        basedOnVersion: 0,
        author: 'Asha',
      }),
    ).resolves.toEqual(saved)

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/documents/5/responses/7')
    expect(init.method).toBe('PUT')
    expect(new Headers(init.headers).get('Content-Type')).toBe('application/json')
    expect(JSON.parse(init.body as string)).toEqual({
      text: 'We comply.',
      based_on_version: 0,
      author: 'Asha',
    })
  })

  it('leaves the author out when there is none, rather than sending an empty one', async () => {
    const fetchMock = respond(200, saved)
    await saveResponse({ documentId: 5, requirementId: 7, text: 'x', basedOnVersion: 1 })
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(JSON.parse(init.body as string)).toEqual({ text: 'x', based_on_version: 1 })
  })

  it('sends an empty text, which clears a response', async () => {
    const fetchMock = respond(200, { ...saved, text: '' })
    await saveResponse({ documentId: 5, requirementId: 7, text: '', basedOnVersion: 1 })
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect((JSON.parse(init.body as string) as { text: string }).text).toBe('')
  })

  it('turns a 409 into a ResponseConflict carrying the stored response', async () => {
    respond(409, { detail: 'Asha saved a newer version first.', current: { ...saved, version: 3 } })
    const error = await saveResponse({
      documentId: 5,
      requirementId: 7,
      text: 'mine',
      basedOnVersion: 1,
    }).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(ResponseConflict)
    expect((error as ResponseConflict).message).toBe('Asha saved a newer version first.')
    expect((error as ResponseConflict).current.version).toBe(3)
  })

  it('keeps a 409 without a usable `current` as an ordinary ApiError', async () => {
    respond(409, { detail: 'Conflict' })
    const error = await saveResponse({
      documentId: 5,
      requirementId: 7,
      text: 'x',
      basedOnVersion: 1,
    }).catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error).not.toBeInstanceOf(ResponseConflict)
  })

  it('passes other failures through untouched', async () => {
    respond(404, { detail: 'Requirement 7 is not part of document 5' })
    await expect(
      saveResponse({ documentId: 5, requirementId: 7, text: 'x', basedOnVersion: 0 }),
    ).rejects.toMatchObject({ status: 404, detail: 'Requirement 7 is not part of document 5' })
  })
})

describe('getResponseHistory', () => {
  it('fetches every saved version of one response', async () => {
    const versions = [
      {
        requirement_id: 7,
        version: 2,
        text: 'new',
        author: 'Ben',
        saved_at: '2026-12-10T09:02:00+00:00',
      },
      {
        requirement_id: 7,
        version: 1,
        text: 'old',
        author: 'Asha',
        saved_at: '2026-12-10T09:00:00+00:00',
      },
    ]
    const fetchMock = respond(200, versions)
    await expect(getResponseHistory(5, 7)).resolves.toEqual(versions)
    expect(fetchMock).toHaveBeenCalledWith('/api/documents/5/responses/7/history', undefined)
  })
})
