// @vitest-environment jsdom
import { act, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '@/api'
import type * as Api from '@/api'
import { FakeEventSource } from '@/test/fakeEventSource'
import { makeJob, makeMatchResult } from '@/test/fixtures'
import { renderWithProviders } from '@/test/render'

import { JobView } from './JobView'

const api = vi.hoisted(() => ({
  getJob: vi.fn(),
  getJobResult: vi.fn(),
  // The match results load saved responses and open a live socket; neither is under test here.
  listResponses: vi.fn(),
  openLiveUpdates: vi.fn(),
}))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  getJob: api.getJob,
  getJobResult: api.getJobResult,
  listResponses: api.listResponses,
  openLiveUpdates: api.openLiveUpdates,
}))

beforeEach(() => {
  FakeEventSource.reset()
  api.listResponses.mockResolvedValue([])
  api.openLiveUpdates.mockReturnValue(vi.fn())
  vi.stubGlobal('EventSource', FakeEventSource)
  window.localStorage.clear()
})

afterEach(() => {
  vi.unstubAllGlobals()
  api.getJob.mockReset()
  api.getJobResult.mockReset()
  api.listResponses.mockReset()
  api.openLiveUpdates.mockReset()
})

describe('JobView', () => {
  it('shows live progress for a running job', async () => {
    api.getJob.mockResolvedValue(makeJob({ stage: 'historical', done: 112, total: 331 }))
    renderWithProviders(<JobView jobId={15} />)

    expect(await screen.findByText(/Searching previous documents/)).toHaveTextContent(
      '112 requirements of 331',
    )
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '112')
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuemax', '331')
    expect(screen.getByText('Running')).toBeInTheDocument()
  })

  it('tells the user a queued job is waiting, with an indeterminate bar', async () => {
    api.getJob.mockResolvedValue(makeJob({ status: 'queued', stage: null, done: 0, total: 0 }))
    renderWithProviders(<JobView jobId={15} />)

    expect(await screen.findByText(/Waiting for a worker/)).toBeInTheDocument()
    expect(screen.getByRole('progressbar')).not.toHaveAttribute('aria-valuenow')
  })

  it('opens the event stream for an unfinished job and updates from it', async () => {
    api.getJob.mockResolvedValue(makeJob({ stage: 'master', done: 1, total: 331 }))
    renderWithProviders(<JobView jobId={15} />)
    await screen.findByText(/Checking the master database/)

    expect(FakeEventSource.instances).toHaveLength(1)
    expect(FakeEventSource.instances[0]?.url).toBe('/api/jobs/15/events')

    act(() =>
      FakeEventSource.instances[0]?.emit(
        'progress',
        makeJob({ stage: 'historical', done: 40, total: 322 }),
      ),
    )
    expect(await screen.findByText(/Searching previous documents/)).toHaveTextContent(
      '40 requirements of 322',
    )
  })

  it('loads and shows the result when the stream says the job is done, then closes the stream', async () => {
    api.getJob.mockResolvedValue(makeJob({ stage: 'historical', done: 321, total: 322 }))
    api.getJobResult.mockResolvedValue(makeMatchResult())
    renderWithProviders(<JobView jobId={15} />)
    await screen.findByText(/Searching previous documents/)

    const source = FakeEventSource.instances[0]!
    act(() =>
      source.emit(
        'done',
        makeJob({ status: 'succeeded', stage: 'historical', done: 322, total: 322 }),
      ),
    )

    expect(await screen.findByRole('heading', { name: 'Deviation List' })).toBeInTheDocument()
    expect(screen.getByText('Done')).toBeInTheDocument()
    expect(screen.queryByRole('progressbar')).toBeNull()
    expect(source.closed).toBe(true)
    expect(api.getJobResult).toHaveBeenCalledWith(15)
  })

  it('does not open a stream, or ask for a result, for a job that has not succeeded', async () => {
    api.getJob.mockResolvedValue(makeJob({ status: 'failed', error: 'IngestError: no text' }))
    renderWithProviders(<JobView jobId={15} />)

    expect(await screen.findByRole('alert')).toHaveTextContent('IngestError: no text')
    expect(FakeEventSource.instances).toHaveLength(0)
    expect(api.getJobResult).not.toHaveBeenCalled()
  })

  it('shows the result straight away for a job that finished before the page opened', async () => {
    api.getJob.mockResolvedValue(makeJob({ status: 'succeeded', done: 322, total: 322 }))
    api.getJobResult.mockResolvedValue(makeMatchResult())
    renderWithProviders(<JobView jobId={15} />)

    expect(await screen.findByRole('tab', { name: /^No Match/ })).toBeInTheDocument()
    expect(FakeEventSource.instances).toHaveLength(0)
  })

  it('says so when the job does not exist', async () => {
    api.getJob.mockRejectedValue(new ApiError(404, 'No job with id 99'))
    renderWithProviders(<JobView jobId={99} />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Job not found')
  })

  it('offers a retry when the server cannot be reached', async () => {
    api.getJob.mockRejectedValueOnce(
      new ApiError(0, 'Cannot reach the server. Is the API running?'),
    )
    renderWithProviders(<JobView jobId={15} />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Cannot reach the server')

    api.getJob.mockResolvedValue(makeJob({ status: 'failed', error: 'x' }))
    act(() => screen.getByRole('button', { name: 'Try again' }).click())
    await waitFor(() => expect(screen.getByText('Failed')).toBeInTheDocument())
  })

  it('summarises an upload and follows the match job it queued', async () => {
    api.getJob.mockImplementation((id: number) =>
      Promise.resolve(
        id === 15
          ? makeJob({
              id: 15,
              task: 'process_document',
              document_name: 'GLATT copy.docx',
              mode: 'match',
              status: 'succeeded',
              document_id: null,
            })
          : makeJob({ id: 17, status: 'running', stage: 'master', done: 3, total: 331 }),
      ),
    )
    api.getJobResult.mockResolvedValue({
      mode: 'match',
      document: { id: 6032, name: 'GLATT copy.docx' },
      extracted: 331,
      added: 331,
      skipped: 12,
      updated: 3,
      with_comments: 90,
      total_comments: 97,
      by_category: { control: 142, safety: 26 },
      by_priority: { critical: 159, medium: 90 },
      unplaced_comments: [{ on: 'Logo', comment: 'Which logo?' }],
      match_job_id: 17,
    })
    renderWithProviders(<JobView jobId={15} />)

    expect(await screen.findByText('Requirements found')).toBeInTheDocument()
    expect(screen.getByText('97 comments in total')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'View stored requirements' })).toHaveAttribute(
      'href',
      '/documents/6032',
    )
    expect(screen.getByText('Not duplicated; comments updated on 3')).toBeInTheDocument()
    expect(screen.getByText(/1 comment is not attached/)).toBeInTheDocument()
    expect(screen.getByText('On “Logo”: Which logo?')).toBeInTheDocument()
    // ...and, underneath, the match job it started.
    expect(await screen.findByText(/Checking the master database/)).toBeInTheDocument()
    expect(api.getJob).toHaveBeenCalledWith(17)
    // The embedded match job must not have overwritten the page's own tab title.
    expect(document.title).toBe('Processing GLATT copy.docx · URS Response')
  })

  it('lists reviewer comments for a comments-mode job', async () => {
    api.getJob.mockResolvedValue(
      makeJob({ task: 'process_document', mode: 'comments', status: 'succeeded' }),
    )
    api.getJobResult.mockResolvedValue({
      mode: 'comments',
      document: { id: null, name: 'Spec.docx' },
      commented_requirements: [
        {
          requirement_text: 'Inlet air shall be 40-80 C.',
          comments: [
            { comment_text: 'Range is 30-90 C.', author: 'Asha', comment_type: 'docx_structured' },
          ],
        },
      ],
      total_comments: 1,
      authors: ['Asha'],
    })
    renderWithProviders(<JobView jobId={15} />)

    expect(await screen.findByText('Inlet air shall be 40-80 C.')).toBeInTheDocument()
    expect(screen.getByText('Range is 30-90 C.')).toBeInTheDocument()
    // Her name appears in the authors summary too; check it is shown with the comment itself.
    const comment = screen.getByText('Range is 30-90 C.').closest('li')
    expect(comment).toHaveTextContent('Asha')
    expect(screen.getByText('Authors').nextSibling).toHaveTextContent('1')
  })
})
