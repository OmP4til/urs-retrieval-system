// @vitest-environment jsdom
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ProgressBar } from './ProgressBar'

describe('ProgressBar', () => {
  it('exposes its value, range and label to assistive technology', () => {
    render(<ProgressBar value={25} max={100} label="Matching requirements" />)
    const bar = screen.getByRole('progressbar', { name: 'Matching requirements' })
    expect(bar).toHaveAttribute('aria-valuenow', '25')
    expect(bar).toHaveAttribute('aria-valuemin', '0')
    expect(bar).toHaveAttribute('aria-valuemax', '100')
  })

  it('omits the value when the total is unknown, which marks it indeterminate', () => {
    render(<ProgressBar value={0} max={0} label="Waiting" />)
    const bar = screen.getByRole('progressbar')
    expect(bar).not.toHaveAttribute('aria-valuenow')
    expect(bar).not.toHaveAttribute('aria-valuemax')
  })

  it('never draws past full', () => {
    const { container } = render(<ProgressBar value={150} max={100} label="Over" />)
    const fill = container.querySelector<HTMLElement>('[role=progressbar] > div')
    expect(fill?.style.width).toBe('100%')
  })
})
