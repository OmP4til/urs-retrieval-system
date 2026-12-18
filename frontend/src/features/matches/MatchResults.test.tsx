// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import type { FeedbackVerdict, LiveHandlers, ReviewerResponse } from '@/api'
import { makeMatchResult, makeRow } from '@/test/fixtures'

import { MatchResults } from './MatchResults'

const api = vi.hoisted(() => ({
  getWordExport: vi.fn(),
  listResponses: vi.fn(),
  saveResponse: vi.fn(),
  openLiveUpdates: vi.fn(),
  listFeedback: vi.fn(),
  saveFeedback: vi.fn(),
  matchDocument: vi.fn(),
}))
const downloadCsv = vi.hoisted(() => vi.fn())

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  getWordExport: api.getWordExport,
  listResponses: api.listResponses,
  saveResponse: api.saveResponse,
  openLiveUpdates: api.openLiveUpdates,
  listFeedback: api.listFeedback,
  saveFeedback: api.saveFeedback,
  matchDocument: api.matchDocument,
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
  api.getWordExport.mockReset().mockResolvedValue({
    available: false,
    message: 'not kept',
    responses: 0,
    in_column: 0,
    columns: [],
    as_comments: 0,
    already_there: 0,
    unplaced: [],
  })
  api.listResponses.mockReset().mockResolvedValue([])
  api.saveResponse.mockReset()
  api.listFeedback.mockReset().mockResolvedValue([])
  api.saveFeedback.mockReset().mockResolvedValue([])
  api.matchDocument.mockReset()
  api.openLiveUpdates.mockReset().mockImplementation((_id: number, handlers: LiveHandlers) => {
    live = handlers
    return vi.fn()
  })
})

function renderResults(result = makeMatchResult(), onMatchAgain?: (jobId: number) => void) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={queryClient}>
      <MatchResults result={result} onMatchAgain={onMatchAgain} />
    </QueryClientProvider>,
  )
  return { result, ...view }
}

// Each list sits behind its tab; `open` picks the tab, `tableFor` opens it and returns its cards.
const open = (name: string) =>
  fireEvent.click(screen.getByRole('tab', { name: new RegExp(`^${name}`) }))
const tableFor = (name: string) => {
  open(name)
  return screen.getByRole('region', { name: `${name} results` })
}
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

  it('has a tab for each list, in order, with its count', () => {
    renderResults()
    expect(screen.getAllByRole('tab').map((tab) => tab.textContent)).toEqual([
      'Deviation List1',
      'Historical Matches3',
      'No Match2',
    ])
    expect(screen.getByText('1 requirement')).toBeInTheDocument()
    expect(screen.getByText('3 requirements')).toBeInTheDocument()
    expect(screen.getByText('2 requirements')).toBeInTheDocument()
  })

  it('orders each list strongest match first', () => {
    renderResults()
    const body = within(tableFor('Historical Matches')).getAllByRole('row').slice(1)
    expect(body.map((row) => row.getAttribute('aria-label'))).toEqual([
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
    open('Historical Matches')
    expect(screen.queryByRole('region', { name: 'Historical Matches results' })).toBeNull()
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

  it('lets a reviewer reuse an earlier comment as the response, without the other reviewer’s name', async () => {
    const user = userEvent.setup()
    api.saveResponse.mockImplementation(
      ({ requirementId, text }: { requirementId: number; text: string }) =>
        Promise.resolve(saved(requirementId, text)),
    )
    renderResults()
    await loaded()

    const table = tableFor('Historical Matches')
    await user.click(within(table).getByRole('button', { name: 'Use as my response' }))

    await waitFor(() => expect(api.saveResponse).toHaveBeenCalledTimes(1))
    expect(api.saveResponse).toHaveBeenCalledWith(
      expect.objectContaining({ requirementId: 103, text: 'We comply', basedOnVersion: 0 }),
    )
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

// --------------------------------------------------------------------------- //
// Marking matches correct or wrong
// --------------------------------------------------------------------------- //
const verdictFor = (
  requirementId: number,
  matched: string,
  verdict: 'correct' | 'incorrect',
): FeedbackVerdict => ({
  requirement_id: requirementId,
  matched_requirement: matched,
  verdict,
  layer: 'historical',
  author: 'Asha',
  created_at: null,
})

async function judging() {
  renderResults()
  open('Historical Matches')
  await waitFor(() =>
    expect(
      screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' }),
    ).toBeEnabled(),
  )
}

describe('verdicts', () => {
  it('loads the verdicts already given for the document', async () => {
    await judging()
    expect(api.listFeedback).toHaveBeenCalledWith(6032)
  })

  it('keeps the buttons switched off until the verdicts have loaded', () => {
    renderResults()
    open('Historical Matches')
    expect(
      screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' }),
    ).toBeDisabled()
  })

  it('shows a verdict someone already gave', async () => {
    api.listFeedback.mockResolvedValue([verdictFor(103, 'old strong', 'incorrect')])
    renderResults()
    open('Historical Matches')
    const wrong = await screen.findByRole('button', { name: 'Mark wrong: Strong historical one.' })
    await waitFor(() => expect(wrong).toHaveAttribute('aria-pressed', 'true'))
    expect(
      screen.getByRole('button', { name: 'Mark correct: Strong historical one.' }),
    ).toHaveAttribute('aria-pressed', 'false')
  })

  it('saves a wrong verdict with what was judged, and shows it at once', async () => {
    const user = userEvent.setup()
    await judging()
    await user.click(screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' }))

    expect(
      screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' }),
    ).toHaveAttribute('aria-pressed', 'true')
    await waitFor(() => expect(api.saveFeedback).toHaveBeenCalledTimes(1))
    expect(api.saveFeedback).toHaveBeenCalledWith({
      documentId: 6032,
      author: '',
      items: [
        {
          requirement_id: 103,
          verdict: 'incorrect',
          layer: 'historical',
          matched_requirement: 'old strong',
          match_source: 'Old.docx',
          comments: '[Asha] We comply',
          similarity: 0.98,
        },
      ],
    })
  })

  it('sends the master answer and its deviation id for a deviation-list match', async () => {
    const user = userEvent.setup()
    await judging()
    open('Deviation List')
    await user.click(
      screen.getByRole('button', { name: 'Mark correct: Loading device shall lift the bin.' }),
    )
    await waitFor(() => expect(api.saveFeedback).toHaveBeenCalled())
    const [call] = api.saveFeedback.mock.calls[0] as [{ items: Record<string, unknown>[] }]
    expect(call.items[0]).toMatchObject({
      requirement_id: 101,
      verdict: 'correct',
      layer: 'master',
      matched_requirement: 'Lifting device provided.',
      comments: 'Agreed: supplied as standard.',
    })
  })

  it('withdraws a verdict when the pressed button is pressed again', async () => {
    const user = userEvent.setup()
    await judging()
    const wrong = screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' })
    await user.click(wrong)
    await user.click(wrong)
    expect(wrong).toHaveAttribute('aria-pressed', 'false')
    await waitFor(() => expect(api.saveFeedback).toHaveBeenCalledTimes(2))
    const [second] = api.saveFeedback.mock.calls[1] as [{ items: { verdict: string }[] }]
    expect(second.items[0]?.verdict).toBe('cleared')
  })

  it('takes a verdict back, and says so, when it could not be saved', async () => {
    const user = userEvent.setup()
    api.saveFeedback.mockRejectedValue(new Error('The database is down.'))
    await judging()
    await user.click(screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' }))

    expect(await screen.findByText('That verdict was not saved')).toBeInTheDocument()
    expect(screen.getByText('The database is down.')).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' }),
    ).toHaveAttribute('aria-pressed', 'false')
  })

  it('marks several ticked rows in one save, then clears the ticks', async () => {
    const user = userEvent.setup()
    await judging()
    await user.click(screen.getByRole('checkbox', { name: 'Select: Strong historical one.' }))
    await user.click(screen.getByRole('checkbox', { name: 'Select: Weak historical one.' }))
    expect(screen.getByText('2 selected')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Mark selected wrong' }))

    await waitFor(() => expect(api.saveFeedback).toHaveBeenCalledTimes(1))
    const [call] = api.saveFeedback.mock.calls[0] as [
      { items: { requirement_id: number; verdict: string }[] },
    ]
    expect(call.items.map((i) => [i.requirement_id, i.verdict]).sort()).toEqual([
      [102, 'incorrect'],
      [103, 'incorrect'],
    ])
    expect(screen.queryByText('2 selected')).toBeNull()
  })

  it('ticks every row of a table with the box in its header', async () => {
    const user = userEvent.setup()
    await judging()
    await user.click(
      screen.getByRole('checkbox', { name: 'Select every row in Historical Matches' }),
    )
    expect(screen.getByText('3 selected')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Clear selection' }))
    expect(screen.queryByText('3 selected')).toBeNull()
  })

  it('puts the verdict in the same cell as the match it judges', async () => {
    await judging()
    for (const name of ['Deviation List', 'Historical Matches']) {
      const table = within(tableFor(name))
      const headers = table.getAllByRole('columnheader').map((header) => header.textContent)
      const found = headers.indexOf('Already answered as')
      for (const row of table.getAllByRole('row').slice(1)) {
        const cell = within(row).getAllByRole('cell')[found]!
        expect(within(cell).getByRole('button', { name: /^Mark correct/ })).toBeInTheDocument()
      }
    }
  })

  it('offers no verdicts on the No Match table, which has no match to judge', async () => {
    await judging()
    expect(within(tableFor('No Match')).queryByRole('checkbox')).toBeNull()
    expect(within(tableFor('No Match')).queryByRole('button', { name: /Mark/ })).toBeNull()
  })

  it('cannot judge a row that has no stored requirement behind it', async () => {
    const result = makeMatchResult()
    result.historical = [
      makeRow({
        requirement: 'Old result row.',
        layer: 'historical',
        matched_requirement: 'x',
        accepted: true,
      }),
    ]
    renderResults(result)
    await loaded()
    open('Historical Matches')
    expect(screen.getByRole('button', { name: 'Mark wrong: Old result row.' })).toBeDisabled()
    expect(screen.getByRole('checkbox', { name: 'Select: Old result row.' })).toBeDisabled()
  })

  it('says how many verdicts are waiting to take effect, and matches again on request', async () => {
    const user = userEvent.setup()
    const onMatchAgain = vi.fn()
    api.matchDocument.mockResolvedValue({ job_id: 77 })
    renderResults(makeMatchResult(), onMatchAgain)
    open('Historical Matches')
    await user.click(
      await screen
        .findByRole('button', { name: 'Mark wrong: Strong historical one.' })
        .then(async (b) => {
          await waitFor(() => expect(b).toBeEnabled())
          return b
        }),
    )

    expect(await screen.findByText(/1 verdict saved/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Match again now' }))
    await waitFor(() => expect(onMatchAgain).toHaveBeenCalledWith(77))
    expect(api.matchDocument).toHaveBeenCalledWith(6032, expect.anything())
  })

  it('does not offer to match again when nobody can act on it', async () => {
    const user = userEvent.setup()
    await judging()
    await user.click(screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' }))
    expect(await screen.findByText(/1 verdict saved/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Match again now' })).toBeNull()
  })

  it('labels a match that a reviewer confirmed, and one carried over from a similar requirement', () => {
    const result = makeMatchResult()
    result.historical = [
      makeRow({
        requirement: 'Confirmed one.',
        requirement_id: 201,
        layer: 'historical',
        accepted: true,
        matched_requirement: 'm1',
        feedback: 'confirmed',
        similarity: 1,
      }),
      makeRow({
        requirement: 'Carried one.',
        requirement_id: 202,
        layer: 'historical',
        accepted: true,
        matched_requirement: 'm2',
        feedback: 'learned',
        similarity: 0.95,
      }),
    ]
    renderResults(result)
    expect(screen.getByText('Confirmed by a reviewer')).toBeInTheDocument()
    expect(
      screen.getByText('Learned from a similar requirement a reviewer confirmed'),
    ).toBeInTheDocument()
  })

  it('explains what earlier verdicts did to this run', () => {
    const result = {
      ...makeMatchResult(),
      learning: {
        verdicts: 40,
        confirmed: 2,
        inherited: 1,
        candidates_excluded: 3,
        historical_threshold: { value: 0.7, base: 0.6, learned: true },
      },
    }
    renderResults(result)
    const note = screen.getByText(/Shaped by reviewers/).parentElement
    expect(note).toHaveTextContent('2 matches used as a reviewer confirmed')
    expect(note).toHaveTextContent('1 match carried over from a near-identical requirement')
    expect(note).toHaveTextContent(
      '3 requirements given a different match because the first was marked wrong',
    )
    expect(note).toHaveTextContent('accepted from 0.70 (it was 0.60)')
  })

  it('says nothing about learning when nothing was learned', () => {
    const result = {
      ...makeMatchResult(),
      learning: {
        verdicts: 0,
        confirmed: 0,
        inherited: 0,
        candidates_excluded: 0,
        historical_threshold: { value: 0.6, base: 0.6, learned: false },
      },
    }
    renderResults(result)
    expect(screen.queryByText(/Shaped by reviewers/)).toBeNull()
  })

  it('cannot judge a result that is not tied to a stored document', () => {
    const result = { ...makeMatchResult(), document: { id: null, name: 'x.docx' } }
    renderResults(result)
    open('Historical Matches')
    expect(
      screen.getByRole('button', { name: 'Mark wrong: Strong historical one.' }),
    ).toBeDisabled()
    expect(api.listFeedback).not.toHaveBeenCalled()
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

    open('No Match')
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
    open('Deviation List')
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

describe('searching the results', () => {
  it('narrows all three tables and says how many are left', async () => {
    const user = userEvent.setup()
    renderResults()

    await user.type(
      screen.getByRole('searchbox', { name: 'Search all three tables' }),
      'historical',
    )

    expect(screen.getByText('Showing 3 of 6 requirements.')).toBeInTheDocument()
    expect(screen.getByText('Strong historical one.')).toBeInTheDocument()
    expect(screen.queryByText('Loading device shall lift the bin.')).not.toBeInTheDocument()
    expect(screen.getByText('0 of 1 requirement')).toBeInTheDocument()
    // The Deviation List and the No Match table hold nothing that says "historical".
    expect(screen.getAllByText('No requirement in this table matches the search')).toHaveLength(2)
  })

  it('needs every word, so a longer search finds fewer rows', async () => {
    const user = userEvent.setup()
    renderResults()
    const box = screen.getByRole('searchbox', { name: 'Search all three tables' })

    await user.type(box, 'historical strong')
    expect(screen.getByText('Showing 1 of 6 requirements.')).toBeInTheDocument()
  })

  it('says so when nothing matches, and Clear search brings every row back', async () => {
    const user = userEvent.setup()
    renderResults()

    await user.type(screen.getByRole('searchbox', { name: 'Search all three tables' }), 'zzzz')
    expect(screen.getByText('No requirement matches that search.')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Clear search' }))
    expect(screen.getByText('Loading device shall lift the bin.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Clear search' })).not.toBeInTheDocument()
  })

  it('still downloads the whole table while a search is on', async () => {
    const user = userEvent.setup()
    renderResults()

    await user.type(screen.getByRole('searchbox', { name: 'Search all three tables' }), 'strong')
    open('Historical Matches')
    await user.click(screen.getByRole('button', { name: 'Download Historical Matches as CSV' }))

    const csv = String(downloadCsv.mock.calls[0]?.[1])
    expect(csv).toContain('Weak historical one.')
    expect(csv).toContain('Strong historical one.')
  })

  it('keeps what a reviewer is typing in a row while the search changes', async () => {
    const user = userEvent.setup()
    // A save that never finishes, so only the text in the box itself can survive.
    api.saveResponse.mockReturnValue(new Promise(() => undefined))
    renderResults()
    await loaded()

    // The second row: with a search on it becomes the first row on screen.
    const box = boxesIn('No Match')[1]
    if (!box) throw new Error('no response box')
    await user.type(box, 'draft answer')

    await user.type(screen.getByRole('searchbox', { name: 'Search all three tables' }), 'unmatched')

    expect(within(tableFor('No Match')).getByDisplayValue('draft answer')).toBeInTheDocument()
  })
})

describe('the tabs', () => {
  it('shows one list at a time and moves between them with the arrow keys', async () => {
    const user = userEvent.setup()
    renderResults()
    const tab = (name: RegExp) => screen.getByRole('tab', { name })
    expect(tab(/^Deviation List/)).toHaveAttribute('aria-selected', 'true')
    expect(screen.getAllByRole('tabpanel')).toHaveLength(1)

    await user.click(tab(/^Deviation List/))
    await user.keyboard('{ArrowRight}')

    expect(tab(/^Historical Matches/)).toHaveFocus()
    expect(tab(/^Historical Matches/)).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByRole('tabpanel')).toHaveAttribute('id', 'table-historical')

    await user.keyboard('{End}')
    expect(tab(/^No Match/)).toHaveFocus()
  })

  it('opens on the first list that has anything in it', () => {
    renderResults({ ...makeMatchResult(), deviation: [] })
    expect(screen.getByRole('tab', { name: /^Historical Matches/ })).toHaveAttribute(
      'aria-selected',
      'true',
    )
  })
})

describe('a long list', () => {
  const many = () => ({
    ...makeMatchResult(),
    deviation: [],
    historical: [],
    no_match: Array.from({ length: 60 }, (_, i) =>
      makeRow({ requirement: `Requirement number ${i + 1}.`, requirement_id: 500 + i }),
    ),
  })

  it('is shown a page at a time', async () => {
    const user = userEvent.setup()
    renderResults(many())
    expect(within(tableFor('No Match')).getAllByRole('row')).toHaveLength(25 + 1)
    expect(screen.getByText(/1–25 of 60/)).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Next' }))
    await user.click(screen.getByRole('button', { name: 'Next' }))

    expect(screen.getByText(/51–60 of 60/)).toBeInTheDocument()
    expect(within(tableFor('No Match')).getAllByRole('row')).toHaveLength(10 + 1)
    expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled()
  })

  it('goes back to the first page when the search changes', async () => {
    const user = userEvent.setup()
    renderResults(many())
    await user.click(screen.getByRole('button', { name: 'Next' }))

    await user.type(
      screen.getByRole('searchbox', { name: 'Search all three tables' }),
      'requirement',
    )

    expect(screen.getByText(/1–25 of 60/)).toBeInTheDocument()
  })
})

describe('details of the search bar', () => {
  it('puts focus back in the search box when it is cleared', async () => {
    const user = userEvent.setup()
    renderResults()
    const box = screen.getByRole('searchbox', { name: 'Search all three tables' })

    await user.type(box, 'zzzz')
    await user.click(screen.getByRole('button', { name: 'Clear search' }))

    expect(box).toHaveFocus()
    expect(box).toHaveValue('')
  })

  it('leaves ticks on hidden rows alone when marking the visible ones', async () => {
    const user = userEvent.setup()
    api.saveFeedback.mockResolvedValue([])
    renderResults()
    await waitFor(() => expect(api.listFeedback).toHaveBeenCalled())

    // Tick two historical rows, then search so that only one of them stays on screen.
    const historical = tableFor('Historical Matches')
    await waitFor(() =>
      expect(
        within(historical).getByRole('checkbox', { name: /Select: Strong historical one/ }),
      ).toBeEnabled(),
    )
    await user.click(
      within(historical).getByRole('checkbox', { name: /Select: Strong historical/ }),
    )
    await user.click(within(historical).getByRole('checkbox', { name: /Select: Weak historical/ }))
    await user.type(screen.getByRole('searchbox', { name: 'Search all three tables' }), 'strong')
    expect(screen.getByText('1 selected')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Clear selection' }))
    await user.clear(screen.getByRole('searchbox', { name: 'Search all three tables' }))

    // The weak row, hidden at the time, is still ticked.
    expect(screen.getByText('1 selected')).toBeInTheDocument()
    expect(
      within(tableFor('Historical Matches')).getByRole('checkbox', {
        name: /Select: Weak historical/,
      }),
    ).toBeChecked()
  })
})
