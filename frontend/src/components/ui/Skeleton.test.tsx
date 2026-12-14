// @vitest-environment jsdom
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { Skeleton } from './Skeleton'

describe('Skeleton', () => {
  it('announces what is loading', () => {
    render(<Skeleton label="Loading documents" />)
    expect(screen.getByRole('status')).toHaveTextContent('Loading documents…')
  })

  it('draws the number of rows asked for, hidden from screen readers', () => {
    const { container } = render(<Skeleton label="Loading" rows={5} />)
    const drawing = container.querySelector('[aria-hidden="true"]')
    expect(drawing?.children).toHaveLength(5)
  })
})
