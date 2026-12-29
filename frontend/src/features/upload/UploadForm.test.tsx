// @vitest-environment jsdom
import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { UploadForm, type UploadSubmission } from './UploadForm'

function setup(props: Partial<Parameters<typeof UploadForm>[0]> = {}, { applyAccept = true } = {}) {
  const onSubmit = vi.fn()
  const user = userEvent.setup({ applyAccept })
  render(
    <MemoryRouter>
      <UploadForm onSubmit={onSubmit} isSubmitting={false} {...props} />
    </MemoryRouter>,
  )
  const fileInput = () => document.querySelector<HTMLInputElement>('input[type=file]')!
  return { onSubmit, user, fileInput }
}

const docx = () => new File(['x'], 'Spec.docx')

const customerBox = () => screen.getByRole('combobox', { name: 'Customer name' })

describe('UploadForm', () => {
  it('cannot be submitted before a file is chosen', () => {
    setup()
    expect(screen.getByRole('button', { name: 'Upload and process' })).toBeDisabled()
  })

  it('submits the chosen file with the default mode and force off', async () => {
    const { onSubmit, user, fileInput } = setup()
    await user.upload(fileInput(), docx())
    await user.type(customerBox(), 'Zydus')
    await user.click(screen.getByRole('button', { name: 'Upload and process' }))

    expect(onSubmit).toHaveBeenCalledTimes(1)
    const [submission] = onSubmit.mock.calls[0] as [UploadSubmission]
    expect(submission.file.name).toBe('Spec.docx')
    expect(submission.mode).toBe('match')
    expect(submission.force).toBe(false)
    expect(submission.customer).toBe('Zydus')
    expect(submission.machineTypes).toEqual([])
  })

  it('submits the mode and force flag the user picked', async () => {
    const { onSubmit, user, fileInput } = setup()
    await user.upload(fileInput(), docx())
    await user.click(screen.getByRole('radio', { name: /Extract and store/ }))
    await user.click(screen.getByRole('checkbox', { name: /Force reprocess/ }))
    await user.type(customerBox(), 'Zydus')
    await user.click(screen.getByRole('button', { name: 'Upload and process' }))

    const [submission] = onSubmit.mock.calls[0] as [UploadSubmission]
    expect(submission.mode).toBe('store')
    expect(submission.force).toBe(true)
  })

  it('offers the three processing modes as one radio group, match first', () => {
    setup()
    const radios = screen.getAllByRole('radio')
    expect(radios).toHaveLength(3)
    expect(radios[0]).toBeChecked()
  })

  it('explains and blocks an unsupported file instead of submitting it', async () => {
    // The input's accept filter is advisory (and a dropped file bypasses it), so the
    // form must check for itself: turn the filter off to simulate that.
    const { onSubmit, user, fileInput } = setup({}, { applyAccept: false })
    await user.upload(fileInput(), new File(['x'], 'sheet.xlsx'))

    expect(screen.getByRole('alert')).toHaveTextContent(/Excel files are not supported/)
    expect(screen.getByRole('button', { name: 'Upload and process' })).toBeDisabled()
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it("shows the server's reason when an upload is refused", () => {
    setup({ serverError: 'The file is larger than the 200 MB limit.' })
    expect(screen.getByRole('alert')).toHaveTextContent('The file is larger than the 200 MB limit.')
  })

  it('disables everything and says so while submitting', () => {
    setup({ isSubmitting: true })
    expect(screen.getByRole('button', { name: 'Uploading…' })).toBeDisabled()
    expect(screen.getByRole('checkbox', { name: /Force reprocess/ })).toBeDisabled()
    screen.getAllByRole('radio').forEach((radio) => expect(radio).toBeDisabled())
  })

  it('lets a wrongly chosen file be removed, which blocks the upload again', async () => {
    const onFileChange = vi.fn()
    const { onSubmit, user, fileInput } = setup({ onFileChange })
    expect(screen.queryByRole('button', { name: 'Remove file' })).toBeNull()

    await user.upload(fileInput(), new File(['x'], 'WrongOne.docx'))
    expect(screen.getByText('WrongOne.docx')).toBeInTheDocument()
    expect(onFileChange).toHaveBeenLastCalledWith(
      expect.objectContaining({ name: 'WrongOne.docx' }),
    )

    await user.click(screen.getByRole('button', { name: 'Remove file' }))

    expect(screen.queryByText('WrongOne.docx')).toBeNull()
    expect(screen.getByText(/Drag a document here/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Remove file' })).toBeNull()
    expect(onFileChange).toHaveBeenLastCalledWith(null)
    expect(screen.getByRole('button', { name: 'Upload and process' })).toBeDisabled()
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('accepts the same file again after it was removed', async () => {
    const { onSubmit, user, fileInput } = setup()
    const wrong = new File(['x'], 'Spec.docx')

    await user.upload(fileInput(), wrong)
    await user.click(screen.getByRole('button', { name: 'Remove file' }))
    // The picker is a fresh one with nothing remembered, so the same file is reported again.
    await user.upload(fileInput(), wrong)
    await user.type(customerBox(), 'Zydus')
    await user.click(screen.getByRole('button', { name: 'Upload and process' }))

    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it('keeps the keyboard on the file picker after the button it was on is gone', async () => {
    const { user, fileInput } = setup()
    await user.upload(fileInput(), docx())
    await user.click(screen.getByRole('button', { name: 'Remove file' }))
    expect(fileInput()).toHaveFocus()
  })

  it('cannot remove the file while it is being uploaded', async () => {
    const user = userEvent.setup({ applyAccept: true })
    const tree = (isSubmitting: boolean) => (
      <MemoryRouter>
        <UploadForm onSubmit={vi.fn()} isSubmitting={isSubmitting} />
      </MemoryRouter>
    )
    const { rerender } = render(tree(false))
    await user.upload(document.querySelector<HTMLInputElement>('input[type=file]')!, docx())
    expect(screen.getByRole('button', { name: 'Remove file' })).toBeEnabled()

    rerender(tree(true))
    expect(screen.getByRole('button', { name: 'Remove file' })).toBeDisabled()
  })

  const OPTIONS = { customers: ['Zydus', 'Cipla'], machine_types: ['Coater', 'Granulator'] }

  it('will not upload until the customer and a machine type are given', async () => {
    const { onSubmit, user, fileInput } = setup({ options: OPTIONS })
    const button = () => screen.getByRole('button', { name: 'Upload and process' })
    await user.upload(fileInput(), docx())
    expect(button()).toBeDisabled()
    expect(screen.getByText('Enter the customer name to upload.')).toBeInTheDocument()

    await user.type(customerBox(), 'zydus')
    expect(screen.getByText(/Zydus is on file/)).toBeInTheDocument()
    expect(screen.getByText('Choose at least one machine type to upload.')).toBeInTheDocument()

    await user.click(screen.getByRole('checkbox', { name: 'Granulator' }))
    await user.click(screen.getByRole('checkbox', { name: 'Coater' }))
    await user.click(button())

    const [submission] = onSubmit.mock.calls[0] as [UploadSubmission]
    expect(submission.customer).toBe('zydus')
    expect(submission.machineTypes).toEqual(['Coater', 'Granulator'])
  })

  it('says when a name is new', async () => {
    const { user } = setup({ options: OPTIONS })
    await user.type(customerBox(), 'Novugen')
    expect(screen.getByText(/New customer/)).toBeInTheDocument()
  })

  it('does not ask whose document it is when only reading comments', async () => {
    const { onSubmit, user, fileInput } = setup({ options: OPTIONS })
    await user.upload(fileInput(), docx())
    await user.click(screen.getByRole('radio', { name: /Comments and responses/ }))
    expect(screen.queryByRole('combobox', { name: 'Customer name' })).toBeNull()

    await user.click(screen.getByRole('button', { name: 'Upload and process' }))
    const [submission] = onSubmit.mock.calls[0] as [UploadSubmission]
    expect(submission.customer).toBe('')
  })

  describe('when the file names its customer', () => {
    const remove = (user: ReturnType<typeof userEvent.setup>) =>
      user.click(screen.getByRole('button', { name: 'Remove file' }))

    it('fills the name in and asks for it to be checked', async () => {
      const findCustomer = vi.fn().mockResolvedValue('Zydus')
      const { onSubmit, user, fileInput } = setup({ findCustomer })
      await user.upload(fileInput(), docx())

      expect(await screen.findByDisplayValue('Zydus')).toBe(customerBox())
      expect(screen.getByText(/Read from the document, please check it/)).toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'Upload and process' }))
      const [submission] = onSubmit.mock.calls[0] as [UploadSubmission]
      expect(submission.customer).toBe('Zydus')
    })

    it('never replaces a name somebody typed', async () => {
      const { user, fileInput } = setup({ findCustomer: vi.fn().mockResolvedValue('Zydus') })
      await user.type(customerBox(), 'Cipla')
      await user.upload(fileInput(), docx())
      expect(customerBox()).toHaveValue('Cipla')
      expect(screen.queryByText(/Read from the document/)).toBeNull()
    })

    it('forgets the name with the file it was read from', async () => {
      const { user, fileInput } = setup({ findCustomer: vi.fn().mockResolvedValue('Zydus') })
      await user.upload(fileInput(), docx())
      await screen.findByDisplayValue('Zydus')
      await remove(user)
      expect(customerBox()).toHaveValue('')
    })

    it('ignores a name that arrives after its file was removed', async () => {
      let answer: (name: string) => void = () => undefined
      const findCustomer = () => new Promise<string>((resolve) => (answer = resolve))
      const { user, fileInput } = setup({ findCustomer })
      await user.upload(fileInput(), docx())
      await remove(user)
      await act(async () => {
        answer('Zydus')
        await Promise.resolve()
      })
      expect(customerBox()).toHaveValue('')
    })

    it('leaves the box empty when the name cannot be read', async () => {
      const { user, fileInput } = setup({
        findCustomer: vi.fn().mockRejectedValue(new Error('down')),
      })
      await user.upload(fileInput(), docx())
      expect(customerBox()).toHaveValue('')
    })
  })
})
