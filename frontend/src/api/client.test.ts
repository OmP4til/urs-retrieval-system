import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiError, describeError, request } from './client'
import { getRequirements, uploadDocument } from './documents'
import { isCommentsResult, isIngestResult, isMatchResult, isTerminal } from './types'
import type { JobResult } from './types'

function respondWith(status: number, body: unknown) {
  const text = body === null ? '' : typeof body === 'string' ? body : JSON.stringify(body)
  // A 204 must have a null body; the Response constructor enforces it.
  const fetchMock = vi.fn().mockResolvedValue(new Response(text === '' ? null : text, { status }))
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('request', () => {
  it('returns the parsed JSON body of a successful response', async () => {
    respondWith(200, { id: 7 })
    await expect(request<{ id: number }>('/jobs/7')).resolves.toEqual({ id: 7 })
  })

  it('prefixes paths with /api', async () => {
    const fetchMock = respondWith(200, {})
    await request('/health')
    expect(fetchMock).toHaveBeenCalledWith('/api/health', undefined)
  })

  it("throws an ApiError carrying the server's explanation", async () => {
    respondWith(415, { detail: 'Excel files are not supported on this branch.' })
    const error = await request('/documents').catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({
      status: 415,
      detail: 'Excel files are not supported on this branch.',
    })
  })

  it('falls back to a generic message when the body is not JSON', async () => {
    respondWith(502, '<html>Bad gateway</html>')
    await expect(request('/documents')).rejects.toMatchObject({
      status: 502,
      detail: 'Request failed (502)',
    })
  })

  it('reports an unreachable server as status 0', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    await expect(request('/health')).rejects.toMatchObject({
      status: 0,
      detail: 'Cannot reach the server. Is the API running?',
    })
  })

  it('tolerates an empty successful body', async () => {
    respondWith(204, null)
    await expect(request('/x')).resolves.toBeNull()
  })
})

describe('describeError', () => {
  it('reads a string detail', () => {
    expect(describeError({ detail: 'nope' }, 'fallback')).toBe('nope')
  })

  it("joins FastAPI's validation messages", () => {
    const body = { detail: [{ msg: 'Field required' }, { msg: 'Bad value' }] }
    expect(describeError(body, 'fallback')).toBe('Field required; Bad value')
  })

  it('falls back for anything else', () => {
    expect(describeError(null, 'fallback')).toBe('fallback')
    expect(describeError({ detail: [] }, 'fallback')).toBe('fallback')
    expect(describeError({ other: 1 }, 'fallback')).toBe('fallback')
  })
})

describe('documents', () => {
  it('builds the requirements query string', async () => {
    const fetchMock = respondWith(200, [])
    await getRequirements(7, { onlyCommented: true, limit: 25, offset: 50 })
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/documents/7/requirements?only_commented=true&limit=25&offset=50',
      undefined,
    )
  })

  it('uploads a file as multipart form data with its mode and force flag', async () => {
    const fetchMock = respondWith(202, {
      document_id: null,
      job_id: 15,
      existing: false,
      message: null,
    })
    const file = new File(['x'], 'Spec.docx')
    await uploadDocument({ file, mode: 'store', force: true })

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    const form = init.body as FormData
    expect(url).toBe('/api/documents')
    expect(init.method).toBe('POST')
    expect((form.get('file') as File).name).toBe('Spec.docx')
    expect(form.get('mode')).toBe('store')
    expect(form.get('force')).toBe('true')
  })
})

describe('result and status guards', () => {
  const match = {
    document: { id: 1, name: 'a' },
    counts: {},
    deviation: [],
    historical: [],
    no_match: [],
  }
  const ingest = {
    mode: 'store',
    document: { id: 1, name: 'a' },
    extracted: 3,
    added: 3,
    skipped: 0,
  }
  const comments = {
    mode: 'comments',
    document: { id: null, name: 'a' },
    commented_requirements: [],
  }

  it('tells the three result shapes apart', () => {
    const asResult = (value: unknown) => value as JobResult
    expect(isMatchResult(asResult(match))).toBe(true)
    expect(isIngestResult(asResult(ingest))).toBe(true)
    expect(isCommentsResult(asResult(comments))).toBe(true)
    expect(isMatchResult(asResult(ingest))).toBe(false)
    expect(isIngestResult(asResult(match))).toBe(false)
  })

  it('knows which job statuses are final', () => {
    expect(isTerminal('succeeded')).toBe(true)
    expect(isTerminal('failed')).toBe(true)
    expect(isTerminal('cancelled')).toBe(true)
    expect(isTerminal('queued')).toBe(false)
    expect(isTerminal('running')).toBe(false)
  })
})
