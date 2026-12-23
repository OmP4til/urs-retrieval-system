// @vitest-environment jsdom
import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as Api from '@/api'
import { renderWithProviders } from '@/test/render'

import { AccountMenu } from './AccountMenu'
import { AccountPage } from './AccountPage'

const api = vi.hoisted(() => ({ getSession: vi.fn(), changePassword: vi.fn(), signOut: vi.fn() }))
const startAgain = vi.hoisted(() => vi.fn())
vi.mock('@/api', async (importOriginal) => ({ ...(await importOriginal<typeof Api>()), ...api }))
vi.mock('@/lib/page', () => ({ startAgain }))

beforeEach(() => {
  startAgain.mockReset()
  api.getSession.mockResolvedValue({
    user: { email: 'asha@glatt.com', name: 'Asha Patel' },
    email_domain: 'glatt.com',
  })
  api.signOut.mockReset().mockResolvedValue(null)
  api.changePassword.mockReset().mockResolvedValue(null)
})

describe('AccountPage', () => {
  it('changes the password and empties the boxes', async () => {
    const user = userEvent.setup()
    renderWithProviders(<AccountPage />)
    expect(await screen.findByText(/Asha Patel \(asha@glatt.com\)/)).toBeInTheDocument()

    await user.type(screen.getByLabelText('Current password'), 'old made-up one')
    await user.type(screen.getByLabelText('New password'), 'new made-up one')
    await user.click(screen.getByRole('button', { name: 'Change password' }))

    expect(await screen.findByText(/Password changed/)).toBeInTheDocument()
    expect(api.changePassword).toHaveBeenCalledWith('old made-up one', 'new made-up one')
    expect(screen.getByLabelText('New password')).toHaveValue('')
  })

  it('can show a password that is being typed', async () => {
    const user = userEvent.setup()
    renderWithProviders(<AccountPage />)
    const box = screen.getByLabelText('New password')
    expect(box).toHaveAttribute('type', 'password')
    await user.click(screen.getByRole('button', { name: 'Show new password' }))
    expect(box).toHaveAttribute('type', 'text')
  })
})

describe('AccountMenu', () => {
  it('says who is signed in and signs them out', async () => {
    const user = userEvent.setup()
    renderWithProviders(<AccountMenu />)
    expect(await screen.findByRole('link', { name: /Asha Patel/ })).toHaveAttribute(
      'href',
      '/account',
    )
    await user.click(screen.getByRole('button', { name: 'Sign out' }))
    expect(api.signOut).toHaveBeenCalled()
    await vi.waitFor(() => expect(startAgain).toHaveBeenCalled())
  })
})
