// @vitest-environment jsdom
import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ResponseConflict, type ReviewerResponse } from '@/api'

import { ResponseCell, SAVE_AFTER_IDLE_MS } from './ResponseCell'

const stored: ReviewerResponse = {
  requirement_id: 7,
  document_id: 5,
  text: 'Stored answer',
  author: 'Asha',
  version: 3,
  updated_at: '2026-12-10T09:30:00+00:00',
}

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
  const props: Props = {
    requirementId: 7,
    label: 'Deviations / Response for: Inlet air',
    defaultText: '',
    saved: undefined,
    canSave: true,
    onSave,
    ...overrides,
  }
  // delay: null stops user-event waiting on timers, which fake timers would never fire.
  const user = userEvent.setup({ delay: null })
  const view = render(<ResponseCell {...props} />)
  const box = () => screen.getByRole('textbox', { name: props.label })
  const rerender = (next: Partial<Props>) => view.rerender(<ResponseCell {...props} {...next} />)
  return { onSave, user, box, rerender, unmount: view.unmount }
}

const idle = (ms = SAVE_AFTER_IDLE_MS + 100) => act(() => vi.advanceTimersByTimeAsync(ms))

beforeEach(() => {
  vi.useFakeTimers()
  // Testing Library drains its async queue with a zero-length timer and advances fake
  // timers only when it sees Jest's global. Under Vitest it does not, and every
  // `await user.type(...)` would wait forever. This shim points it at Vitest's timers.
  vi.stubGlobal('jest', { advanceTimersByTime: (ms: number) => vi.advanceTimersByTime(ms) })
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('what the box shows', () => {
  it('starts with the default text when nothing is saved', () => {
    const { box } = setup({ defaultText: 'Agreed: supplied as standard.' })
    expect(box()).toHaveValue('Agreed: supplied as standard.')
  })

  it('shows the saved response over the default, and who saved it', () => {
    const { box } = setup({ defaultText: 'default', saved: stored })
    expect(box()).toHaveValue('Stored answer')
    expect(screen.getByText(/Saved by Asha/)).toBeInTheDocument()
  })

  it('is named for assistive technology', () => {
    setup()
    expect(
      screen.getByRole('textbox', { name: 'Deviations / Response for: Inlet air' }),
    ).toBeInTheDocument()
  })

  it('cannot be edited while the saved responses are still loading', () => {
    const { box } = setup({ canSave: false })
    expect(box()).toHaveAttribute('readonly')
  })

  it('cannot be edited, and says why, for a result with no requirement id', () => {
    const { box } = setup({ requirementId: null })
    expect(box()).toHaveAttribute('readonly')
    expect(screen.getByText(/run the match again to enable saving/)).toBeInTheDocument()
  })

  it('picks up someone else’s save as it happens, when you are not editing', () => {
    const { box, rerender } = setup({ saved: stored })
    rerender({ saved: { ...stored, text: 'Ben changed it', author: 'Ben', version: 4 } })
    expect(box()).toHaveValue('Ben changed it')
    expect(screen.getByText(/Saved by Ben/)).toBeInTheDocument()
  })
})

describe('saving', () => {
  it('waits until typing stops, then saves once with the text', async () => {
    const { user, box, onSave } = setup()
    await user.type(box(), 'We comply')

    expect(onSave).not.toHaveBeenCalled()
    expect(screen.getByText('Unsaved changes')).toBeInTheDocument()

    await idle()
    expect(onSave).toHaveBeenCalledTimes(1)
    expect(onSave).toHaveBeenCalledWith(7, 'We comply', 0)
  })

  it('does not save at every keystroke: a pause restarts the wait', async () => {
    const { user, box, onSave } = setup()
    await user.type(box(), 'We ')
    await idle(SAVE_AFTER_IDLE_MS - 400)
    await user.type(box(), 'comply')
    await idle(SAVE_AFTER_IDLE_MS - 400)
    expect(onSave).not.toHaveBeenCalled()

    await idle(600)
    expect(onSave).toHaveBeenCalledTimes(1)
    expect(onSave).toHaveBeenCalledWith(7, 'We comply', 0)
  })

  it('saves at once when the box loses focus', async () => {
    const { user, box, onSave } = setup()
    await user.type(box(), 'Quick')
    await user.tab()
    await idle(10)
    expect(onSave).toHaveBeenCalledWith(7, 'Quick', 0)
  })

  it('bases the save on the version of the response it started from', async () => {
    const { user, box, onSave } = setup({ saved: stored })
    await user.type(box(), '!')
    await idle()
    expect(onSave).toHaveBeenCalledWith(7, 'Stored answer!', 3)
  })

  it('says it is saving, then saved', async () => {
    let finish: (value: ReviewerResponse) => void = () => undefined
    const { user, box, onSave } = setup()
    onSave.mockImplementation(() => new Promise<ReviewerResponse>((resolve) => (finish = resolve)))

    await user.type(box(), 'x')
    await idle()
    expect(screen.getByText('Saving…')).toBeInTheDocument()

    await act(() => Promise.resolve(finish({ ...stored, text: 'x', version: 1, author: 'Me' })))
    expect(screen.getByText(/Saved/)).toBeInTheDocument()
  })

  it('does not save if the text was typed back to what is already stored', async () => {
    const { user, box, onSave } = setup({ saved: stored })
    await user.type(box(), 'x')
    await user.type(box(), '{Backspace}')
    await idle()
    expect(onSave).not.toHaveBeenCalled()
  })

  it('saves an emptied box as an empty response', async () => {
    const { user, box, onSave } = setup({ saved: stored })
    await user.clear(box())
    await idle()
    expect(onSave).toHaveBeenCalledWith(7, '', 3)
  })

  it('keeps typing made while a save is running, and saves it next, from the new version', async () => {
    const finishers: ((value: ReviewerResponse) => void)[] = []
    const { user, box, onSave } = setup()
    onSave.mockImplementation(
      () => new Promise<ReviewerResponse>((resolve) => finishers.push(resolve)),
    )

    await user.type(box(), 'one')
    await idle()
    expect(onSave).toHaveBeenCalledTimes(1)

    await user.type(box(), ' two') // typed during the first save
    await act(() => Promise.resolve(finishers[0]!({ ...stored, text: 'one', version: 1 })))
    await idle()

    expect(onSave).toHaveBeenCalledTimes(2)
    expect(onSave).toHaveBeenLastCalledWith(7, 'one two', 1)
    expect(box()).toHaveValue('one two')
  })

  it('saves a half-typed response if the user leaves the page', async () => {
    const { user, box, onSave, unmount } = setup()
    await user.type(box(), 'Do not lose me')
    unmount()
    await idle(10)
    expect(onSave).toHaveBeenCalledWith(7, 'Do not lose me', 0)
  })
})

describe('when someone else saved first', () => {
  const theirs: ReviewerResponse = { ...stored, text: 'Ben’s answer', author: 'Ben', version: 4 }

  async function conflicted() {
    const view = setup({ saved: stored })
    view.onSave.mockRejectedValueOnce(
      new ResponseConflict('Ben saved a newer version first.', theirs),
    )
    await view.user.type(view.box(), ' mine')
    await idle()
    return view
  }

  it('shows their version beside the reviewer’s own, and does not discard either', async () => {
    const { box } = await conflicted()
    const alert = screen.getByRole('alert')
    expect(alert).toHaveTextContent('Ben')
    expect(alert).toHaveTextContent('Ben’s answer')
    expect(alert).toHaveTextContent('the other stays in the history')
    expect(box()).toHaveValue('Stored answer mine') // the reviewer's own text is still there
  })

  it('does not re-send the stale edit while the reviewer is still deciding', async () => {
    const { user, box, onSave } = await conflicted()
    await user.click(box())
    await user.tab() // focus leaves the box: a blur
    await idle()
    expect(onSave).toHaveBeenCalledTimes(1) // only the original, refused, save
  })

  it('"Use theirs" drops the reviewer’s edit and shows what is stored', async () => {
    const { user, box, rerender } = await conflicted()
    rerender({ saved: theirs }) // the hook has learnt the stored version
    await user.click(screen.getByRole('button', { name: 'Use theirs' }))

    expect(screen.queryByRole('alert')).toBeNull()
    expect(box()).toHaveValue('Ben’s answer')
  })

  it('"Overwrite with mine" saves again, on top of their version', async () => {
    const { user, onSave } = await conflicted()
    await user.click(screen.getByRole('button', { name: 'Overwrite with mine' }))
    await idle(10)

    expect(onSave).toHaveBeenLastCalledWith(7, 'Stored answer mine', 4)
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('can conflict again if someone saves yet again, and the choice repeats', async () => {
    const { user, onSave } = await conflicted()
    onSave.mockRejectedValueOnce(
      new ResponseConflict('Cleo saved a newer version first.', {
        ...theirs,
        author: 'Cleo',
        version: 5,
      }),
    )
    await user.click(screen.getByRole('button', { name: 'Overwrite with mine' }))
    await idle(10)

    expect(screen.getByRole('alert')).toHaveTextContent('Cleo')
  })
})

describe('when saving fails for another reason', () => {
  it('says so and offers to try again, keeping the text', async () => {
    const { user, box, onSave } = setup()
    onSave.mockRejectedValueOnce(new Error('Cannot reach the server. Is the API running?'))
    await user.type(box(), 'Keep me')
    await idle()

    expect(screen.getByRole('alert')).toHaveTextContent('Cannot reach the server')
    expect(box()).toHaveValue('Keep me')
    expect(box()).toHaveAttribute('aria-invalid', 'true')

    await user.click(screen.getByRole('button', { name: 'Try again' }))
    await idle(10)
    expect(onSave).toHaveBeenCalledTimes(2)
    expect(screen.queryByRole('alert')).toBeNull()
  })
})
