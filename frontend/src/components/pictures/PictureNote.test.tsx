// @vitest-environment jsdom
import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'

import { PictureNote } from './PictureNote'

const picture = { document_id: 7, keys: ['abc'], read: true }

describe('PictureNote', () => {
  it('shows nothing for a text without a picture', () => {
    const { container } = render(<PictureNote picture={null} text="Tank" subject="Tank" />)
    expect(container).toBeEmptyDOMElement()
  })

  it('asks to check a text that was read from a picture, and shows the picture when asked', async () => {
    render(<PictureNote picture={picture} text="The tank shall hold 300 l." subject="the tank" />)
    expect(screen.getByText('Read from a picture, please check')).toBeInTheDocument()
    expect(screen.queryByRole('img')).not.toBeInTheDocument() // not fetched until wanted

    await userEvent.click(screen.getByRole('button', { name: /show picture for: the tank/i }))
    const image = screen.getByRole('img', { name: 'Original picture for: the tank' })
    expect(image).toHaveAttribute('src', '/api/documents/7/pictures/abc')

    await userEvent.click(screen.getByRole('button', { name: /hide picture/i }))
    expect(screen.queryByRole('img')).not.toBeInTheDocument()
  })

  it('explains the mark left where a sign could not be read', () => {
    render(<PictureNote picture={picture} text="Ra [?] 0.4 µm" subject="finish" />)
    expect(screen.getByText(/\[\?\] is a sign that could not be read/)).toBeInTheDocument()
  })

  it('offers a drawing without a warning, and every picture of a text', async () => {
    const drawings = { document_id: 7, keys: ['a', 'b'], read: false }
    render(<PictureNote picture={drawings} text="See the plan" subject="the plan" />)
    expect(screen.queryByText(/please check/)).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /show 2 pictures/i }))
    expect(screen.getAllByRole('img')).toHaveLength(2)
  })

  it('says so when the picture cannot be shown', async () => {
    render(<PictureNote picture={picture} text="Tank" subject="the tank" />)
    await userEvent.click(screen.getByRole('button', { name: /show picture/i }))
    fireEvent.error(screen.getByRole('img'))
    expect(screen.getByText(/look for it in the original Word file/i)).toBeInTheDocument()
  })
})
