// @vitest-environment jsdom
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'

import { MatchingExplainer } from './MatchingExplainer'

describe('MatchingExplainer', () => {
  it('starts closed and opens on request', async () => {
    const user = userEvent.setup()
    const { container } = render(<MatchingExplainer />)
    const details = container.querySelector('details')

    expect(details).not.toHaveAttribute('open')
    await user.click(screen.getByText('About semantic matching (meaning-based)'))
    expect(details).toHaveAttribute('open')
  })

  it('states the limit the reader has to check for themselves', () => {
    render(<MatchingExplainer />)
    expect(screen.getByText(/numbers are not reasoned about/)).toBeInTheDocument()
  })
})
