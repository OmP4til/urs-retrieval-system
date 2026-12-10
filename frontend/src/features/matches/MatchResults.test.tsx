// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import type { LiveHandlers, ReviewerResponse } from '@/api'
import { makeMatchResult } from '@/test/fixtures'

import { MatchResults } from './MatchResults'

const api = vi.hoisted(() => ({
  listResponses: vi.fn(),
  saveResponse: vi.fn(),
  openLiveUpdates: vi.fn(),
}))
const downloadCsv = vi.hoisted(() => vi.fn())

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  listResponses: api.listResponses,
  saveResponse: api.saveResponse,
  openLiveUpdates: api.openLiveUpdates,
}))
vi.mock('@/lib/download', () => ({ downloadCsv }))

const saved = (requirementId: number, text: string, version = 1): ReviewerResponse => ({
  requirement_id: requirementId,
  document_id: 6032,
  text,
  author: 'Asha',
  version,
  updated_at: '2026-12-10T09:30:00+00:00',
})

let live: LiveHandlers

beforeEach(() => {
  window.localStorage.clear()
  downloadCsv.mockClear()
  api.listResponses.mockReset().mockResolvedValue([])
  api.saveResponse.mockReset()
  api.openLiveUpdates.mockReset().mockImplementation((_id: number, handlers: LiveHandlers) => {
    live = handlers
    return vi.fn()
  })
})

function renderResults(result = makeMatchResult()) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={queryClient}>
      <MatchResults result={result} />
    </QueryClientProvider>,
  )
  return { result, ...view }
}

// The scrollable box holding a table is its own labelled region, distinct from the section around it.
const tableFor = (name: string) => screen.getByRole('region', { name: `${name} table` })
const boxesIn = (name: string) => within(tableFor(name)).getAllByRole('textbox')

async function loaded() {
  await waitFor(() => expect(boxesIn('No Match')[0]).not.toHaveAttribute('readonly'))
}

describe('the results', () => {
  it('shows the four counts', () => {
    renderResults()
    expect(screen.getByText('Total URS requirements').nextSibling).toHaveTextContent('6')
    expect(screen.getByText('Deviation list matches').nextSibling).toHaveTextContent('1')
    expect(screen.getByText('Historical matches').nextSibling).toHaveTextContent('3')
    expect(screen.getByText('No match').nextSibling).toHaveTextContent('2')
  })

  it('shows the three tables in order, each with its own count', () => {
    renderResults()
    const headings = screen.getAllByRole('heading', { level: 3 }).map((h) => h.textContent)
    expect(headings.slice(0, 3)).toEqual(['Deviation List', 'Historical Matches', 'No Match'])
    expect(screen.getByText('1 requirement')).toBeInTheDocument()
    expect(screen.getByText('3 requirements')).toBeInTheDocument()
    expect(screen.getByText('2 requirements')).toBeInTheDocument()
  })

  it('orders each table strongest match first', () => {
    renderResults()
    const body = within(tableFor('Historical Matches')).getAllByRole('row').slice(1)
    const first = body.map((row) => within(row).getAllByRole('cell')[0]?.textContent)
    expect(first).toEqual([
      'Strong historical one.',
      'Middle historical one.',
      'Weak historical one.',
    ])
  })

  it('shows scores to two decimals', () => {
    renderResults()
    expect(within(tableFor('Historical Matches')).getByText('0.98')).toBeInTheDocument()
  })

  it('says plainly when a table has nothing in it, and offers no download', () => {
    const empty = {
      ...makeMatchResult(),
      historical: [],
      counts: { total: 3, deviation: 1, historical: 0, no_match: 2 },
    }
    renderResults(empty)
    expect(screen.queryByRole('region', { name: 'Historical Matches table' })).toBeNull()
    expect(
      screen.getByText('No requirement matched a previously processed document.'),
    ).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Download Historical Matches as CSV' })).toBeNull()
  })
})

describe('responses', () => {
  it('loads the saved responses for the document', async () => {
    renderResults()
    await loaded()
    expect(api.listResponses).toHaveBeenCalledWith(6032)
  })

  it('shows the master database answer until someone saves a different one', async () => {
    renderResults()
    await loaded()
    expect(boxesIn('Deviation List')[0]).toHaveValue('Agreed: supplied as standard.')
  })

  it('shows a saved response in place of the default, and who wrote it', async () => {
    api.listResponses.mockResolvedValue([saved(101, 'Our reviewed answer')])
    renderResults()
    await waitFor(() => expect(boxesIn('Deviation List')[0]).toHaveValue('Our reviewed answer'))
    expect(screen.getByText(/Saved by Asha/)).toBeInTheDocument()
  })

  it('keeps editing switched off until the saved responses have loaded', async () => {
    let finish: (value: ReviewerResponse[]) => void = () => undefined
    api.listResponses.mockReturnValue(
      new Promise<ReviewerResponse[]>((resolve) => (finish = resolve)),
    )
    renderResults()

    expect(boxesIn('No Match')[0]).toHaveAttribute('readonly')
    await act(() => Promise.resolve(finish([])))
    await loaded()
  })

  it('saves what is typed against the right requirement, with the version and the name', async () => {
    const user = userEvent.setup()
    api.saveResponse.mockImplementation(
      ({ requirementId, text }: { requirementId: number; text: string }) =>
        Promise.resolve(saved(requirementId, text)),
    )
    renderResults()
    await loaded()

    await user.type(screen.getByRole('textbox', { name: 'Your name' }), 'Asha Patel')
    await user.type(boxesIn('No Match')[1]!, 'We will supply X.')
    await user.tab()

    await waitFor(() => expect(api.saveResponse).toHaveBeenCalledTimes(1))
    expect(api.saveResponse).toHaveBeenCalledWith({
      documentId: 6032,
      requirementId: 106, // the second unmatched requirement
      text: 'We will supply X.',
      basedOnVersion: 0,
      author: 'Asha Patel',
    })
  })

  it('bases a save on the version already stored', async () => {
    const user = userEvent.setup()
    api.listResponses.mockResolvedValue([saved(105, 'Existing', 4)])
    api.saveResponse.mockImplementation(
      ({ requirementId, text }: { requirementId: number; text: string }) =>
        Promise.resolve(saved(requirementId, text, 5)),
    )
    renderResults()
    await waitFor(() =>
      expect(boxesIn('No Match').some((b) => (b as HTMLTextAreaElement).value === 'Existing')).toBe(
        true,
      ),
    )

    const box = boxesIn('No Match').find((b) => (b as HTMLTextAreaElement).value === 'Existing')!
    await user.type(box, ' plus more')
    await user.tab()

    await waitFor(() => expect(api.saveResponse).toHaveBeenCalled())
    expect(api.saveResponse).toHaveBeenCalledWith(
      expect.objectContaining({
        requirementId: 105,
        basedOnVersion: 4,
        text: 'Existing plus more',
      }),
    )
  })

  it('remembers the reviewer’s name for next time', async () => {
    const user = userEvent.setup()
    renderResults()
    await user.type(screen.getByRole('textbox', { name: 'Your name' }), 'Asha')
    expect(window.localStorage.getItem('urs.authorName')).toBe('"Asha"')
  })

  it('shows another reviewer’s save as it happens', async () => {
    renderResults()
    await loaded()

    act(() =>
      live.onEvent({
        type: 'response_saved',
        document_id: 6032,
        response: { ...saved(105, 'Ben just wrote this'), author: 'Ben' },
      }),
    )

    await waitFor(() =>
      expect(
        boxesIn('No Match').some((b) => (b as HTMLTextAreaElement).value === 'Ben just wrote this'),
      ).toBe(true),
    )
    expect(screen.getByText(/Saved by Ben/)).toBeInTheDocument()
  })

  it('says whether it is receiving live changes', () => {
    renderResults()
    expect(screen.getByText(/Connecting/)).toBeInTheDocument()
    act(() => live.onStatus('live'))
    expect(screen.getByText(/Live: changes by others appear here/)).toBeInTheDocument()
    act(() => live.onStatus('reconnecting'))
    expect(screen.getByText(/Reconnecting/)).toBeInTheDocument()
  })

  it('says so, and offers a retry, when the saved responses cannot be loaded', async () => {
    api.listResponses.mockRejectedValueOnce(new Error('Cannot reach the server'))
    const user = userEvent.setup()
    renderResults()

    expect(await screen.findByText('Could not load the saved responses')).toBeInTheDocument()
    expect(boxesIn('No Match')[0]).toHaveAttribute('readonly')

    await user.click(screen.getByRole('button', { name: 'Try again' }))
    await loaded()
    expect(screen.queryByText('Could not load the saved responses')).toBeNull()
  })

  it('cannot save for a result that is not tied to a stored document', () => {
    const result = { ...makeMatchResult(), document: { id: null, name: 'Scratch.docx' } }
    renderResults(result)

    expect(screen.getByText(/not tied to a stored document/)).toBeInTheDocument()
    expect(api.listResponses).not.toHaveBeenCalled()
    expect(api.openLiveUpdates).not.toHaveBeenCalled()
    expect(boxesIn('No Match')[0]).toHaveAttribute('readonly')
  })
})

describe('exports', () => {
  it('downloads one table as CSV, using saved responses', async () => {
    const user = userEvent.setup()
    api.listResponses.mockResolvedValue([saved(106, 'Saved on the server')])
    renderResults()
    await waitFor(() =>
      expect(
        boxesIn('No Match').some((b) => (b as HTMLTextAreaElement).value === 'Saved on the server'),
      ).toBe(true),
    )

    await user.click(screen.getByRole('button', { name: 'Download No Match as CSV' }))

    expect(downloadCsv).toHaveBeenCalledTimes(1)
    const [filename, csv] = downloadCsv.mock.calls[0] as [string, string]
    expect(filename).toBe('no_match_list_GLATT copy.csv')
    expect(csv).toContain('Second unmatched requirement.,Saved on the server,')
    expect(csv.split('\r\n')[0]).toContain('URS Requirement')
  })

  it('includes the master answer for a requirement nobody has changed', async () => {
    const user = userEvent.setup()
    renderResults()
    await loaded()
    await user.click(screen.getByRole('button', { name: 'Download Deviation List as CSV' }))
    expect((downloadCsv.mock.calls[0] as [string, string])[1]).toContain(
      'Agreed: supplied as standard.',
    )
  })

  it('downloads everything in one file', async () => {
    const user = userEvent.setup()
    api.listResponses.mockResolvedValue([saved(103, 'Historical answer')])
    renderResults()
    await waitFor(() =>
      expect(
        boxesIn('Historical Matches').some(
          (b) => (b as HTMLTextAreaElement).value === 'Historical answer',
        ),
      ).toBe(true),
    )

    await user.click(screen.getByRole('button', { name: 'Download all results as CSV' }))

    const [filename, csv] = downloadCsv.mock.calls[0] as [string, string]
    expect(filename).toBe('all_matching_results_GLATT copy.csv')
    expect(csv.split('\r\n')).toHaveLength(1 + 6)
    expect(csv).toContain('Historical answer')
  })
})
