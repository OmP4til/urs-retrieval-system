// @vitest-environment jsdom
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { ResponseConflict, type ReviewerResponse } from '@/api'

import { UseCommentButton } from './UseCommentButton'

const SAVED: ReviewerResponse = {
  requirement_id: 5,
  document_id: 7,
  text: 'Typed earlier',
  author: 'Om',
  version: 2,
  updated_at: '2026-12-18T10:00:00Z',
}

describe('UseCommentButton', () => {
  it('saves the words of the comment, without the author, as the response', async () => {
    const onSave = vi.fn().mockResolvedValue(SAVED)
    render(
      <UseCommentButton
        comment="[Khatib, Mohammed] Complied with."
        requirementId={5}
        saved={undefined}
        canSave
        onSave={onSave}
      />,
    )

    await userEvent.click(screen.getByRole('button', { name: 'Use as my response' }))

    expect(onSave).toHaveBeenCalledWith(5, 'Complied with.', 0)
    expect(await screen.findByRole('status')).toHaveTextContent('Saved as your response')
  })

  it('offers to replace a response that is already there, building on its version', async () => {
    const onSave = vi.fn().mockResolvedValue(SAVED)
    render(
      <UseCommentButton
        comment="[A] New words."
        requirementId={5}
        saved={SAVED}
        canSave
        onSave={onSave}
      />,
    )

    await userEvent.click(screen.getByRole('button', { name: 'Replace my response with this' }))
    expect(onSave).toHaveBeenCalledWith(5, 'New words.', 2)
  })

  it('has nothing to offer when the response already is that comment', () => {
    render(
      <UseCommentButton
        comment="[A] Typed earlier"
        requirementId={5}
        saved={SAVED}
        canSave
        onSave={vi.fn()}
      />,
    )
    expect(screen.queryByRole('button')).not.toBeInTheDocument()
  })

  it('says when someone else saved first', async () => {
    const onSave = vi.fn().mockRejectedValue(new ResponseConflict('newer', SAVED))
    render(
      <UseCommentButton
        comment="[A] Words."
        requirementId={5}
        saved={undefined}
        canSave
        onSave={onSave}
      />,
    )

    await userEvent.click(screen.getByRole('button'))
    expect(await screen.findByRole('alert')).toHaveTextContent('Someone saved a response just now')
  })

  it('is switched off while responses cannot be saved', () => {
    render(
      <UseCommentButton
        comment="[A] Words."
        requirementId={5}
        saved={undefined}
        canSave={false}
        onSave={vi.fn()}
      />,
    )
    expect(screen.getByRole('button')).toBeDisabled()
  })
})
