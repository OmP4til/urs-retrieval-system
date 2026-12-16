// @vitest-environment jsdom
import { render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { FilePreview } from './FilePreview'
import { MAX_DOCX_PREVIEW_BYTES } from './previewKind'

const docx = vi.hoisted(() => ({ renderAsync: vi.fn() }))
vi.mock('docx-preview', () => docx)

function file(name: string, size = 1000): File {
  const made = new File(['x'], name)
  Object.defineProperty(made, 'size', { value: size })
  return made
}

beforeEach(() => {
  docx.renderAsync.mockReset().mockResolvedValue(undefined)
})

describe('FilePreview', () => {
  it('says what it is for before a file is chosen', () => {
    render(<FilePreview source={null} />)
    expect(screen.getByText('Nothing to preview yet')).toBeInTheDocument()
  })

  it('opens a PDF in a framed viewer, titled with the file name', () => {
    render(<FilePreview source={{ file: file('URS.pdf'), url: 'blob:abc' }} />)
    const frame = screen.getByTitle('Preview of URS.pdf')
    expect(frame).toHaveAttribute('src', 'blob:abc#view=FitH')
    expect(screen.getByText('URS.pdf')).toBeInTheDocument()
  })

  it('draws a Word file page by page, and shows the pages once drawn', async () => {
    const chosen = file('URS.docx')
    render(<FilePreview source={{ file: chosen, url: null }} />)

    await waitFor(() =>
      expect(screen.getByRole('region', { name: 'Pages of the chosen document' })).toBeVisible(),
    )
    expect(docx.renderAsync).toHaveBeenCalledTimes(1)
    expect(docx.renderAsync.mock.calls[0]?.[0]).toBe(chosen)
    // Pictures inside the file stay as data: addresses, which the page's security rules allow.
    expect(docx.renderAsync.mock.calls[0]?.[3]).toMatchObject({
      useBase64URL: true,
      renderAltChunks: false,
    })
  })

  it('says so, and still lets the upload go ahead, when a Word file cannot be drawn', async () => {
    docx.renderAsync.mockRejectedValue(new Error('corrupt'))
    render(<FilePreview source={{ file: file('Bad.docx'), url: null }} />)

    expect(await screen.findByText(/could not be drawn here/)).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Pages of the chosen document' })).toBeNull()
  })

  it('does not try to draw a Word file too large for the browser', () => {
    render(
      <FilePreview source={{ file: file('Huge.docx', MAX_DOCX_PREVIEW_BYTES + 1), url: null }} />,
    )
    expect(screen.getByText(/too large to draw/)).toBeInTheDocument()
    expect(docx.renderAsync).not.toHaveBeenCalled()
  })

  it('explains that an old .doc cannot be previewed', () => {
    render(<FilePreview source={{ file: file('Old.doc'), url: null }} />)
    expect(screen.getByText(/Old .doc files cannot be previewed/)).toBeInTheDocument()
    expect(docx.renderAsync).not.toHaveBeenCalled()
  })
})
