// @vitest-environment jsdom
import { QueryClientProvider, useQuery } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getHealth, type Session } from '@/api'
import { createQueryClient } from '@/app/queryClient'

import { AuthGate } from './AuthGate'

const startAgain = vi.hoisted(() => vi.fn())
vi.mock('@/lib/page', () => ({ startAgain }))

const nobody: Session = { user: null, email_domain: 'glatt.com' }
const asha: Session = {
  user: { email: 'asha@glatt.com', name: 'Asha Patel' },
  email_domain: 'glatt.com',
}

/** A tiny server: a session, an answer for each sign-in, and one page of data behind it. */
let session: Session
let refusal: { status: number; detail: string } | null
const calls: { path: string; body: unknown }[] = []

beforeEach(() => {
  session = nobody
  refusal = null
  calls.length = 0
  startAgain.mockReset()
  vi.stubGlobal(
    'fetch',
    vi.fn((path: string, init?: RequestInit) => {
      const body: unknown = typeof init?.body === 'string' ? JSON.parse(init.body) : null
      calls.push({ path, body })
      const answer = (status: number, value: unknown) =>
        Promise.resolve(new Response(JSON.stringify(value), { status }))
      if (path === '/api/auth/session') return answer(200, session)
      if (path === '/api/auth/login' || path === '/api/auth/register') {
        if (refusal) return answer(refusal.status, { detail: refusal.detail })
        session = asha
        return answer(200, session)
      }
      return session.user ? answer(200, {}) : answer(401, { detail: 'Sign in to continue.' })
    }),
  )
})

afterEach(() => vi.unstubAllGlobals())

function Page() {
  const { refetch } = useQuery({ queryKey: ['page'], queryFn: getHealth })
  return (
    <>
      <textarea aria-label="Response" />
      <button onClick={() => void refetch()}>Load</button>
    </>
  )
}

function open() {
  render(
    <QueryClientProvider client={createQueryClient()}>
      <AuthGate>
        <Page />
      </AuthGate>
    </QueryClientProvider>,
  )
}

const page = () => screen.queryByRole('textbox', { name: 'Response' })

describe('AuthGate', () => {
  it('asks a stranger to sign in, then opens the app', async () => {
    const user = userEvent.setup()
    open()
    await user.type(await screen.findByLabelText('Work email'), 'asha@glatt.com')
    expect(page()).not.toBeInTheDocument()
    await user.type(screen.getByLabelText('Password'), 'a made-up one')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))

    await waitFor(() => expect(page()).toBeInTheDocument())
    expect(calls).toContainEqual({
      path: '/api/auth/login',
      body: { email: 'asha@glatt.com', password: 'a made-up one' },
    })
  })

  it('shows the server’s reason when signing in is refused', async () => {
    const user = userEvent.setup()
    refusal = { status: 401, detail: 'The email address or the password is wrong.' }
    open()
    await user.type(await screen.findByLabelText('Work email'), 'asha@glatt.com')
    await user.type(screen.getByLabelText('Password'), 'wrong')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('password is wrong')
    expect(page()).not.toBeInTheDocument()
  })

  it('creates an account with a name', async () => {
    const user = userEvent.setup()
    open()
    await user.click(await screen.findByRole('button', { name: 'Create an account' }))
    expect(screen.getByText('Must end in @glatt.com.')).toBeInTheDocument()
    await user.type(screen.getByLabelText('Full name'), 'Asha Patel')
    await user.type(screen.getByLabelText('Work email'), 'asha@glatt.com')
    await user.type(screen.getByLabelText('Password'), 'a made-up one')
    await user.click(screen.getByRole('button', { name: 'Create account' }))
    await waitFor(() => expect(page()).toBeInTheDocument())
    expect(calls).toContainEqual({
      path: '/api/auth/register',
      body: { name: 'Asha Patel', email: 'asha@glatt.com', password: 'a made-up one' },
    })
  })

  it('goes straight in when already signed in', async () => {
    session = asha
    open()
    await waitFor(() => expect(page()).toBeInTheDocument())
  })

  it('keeps what was being typed when the session ends, and carries on after signing in', async () => {
    const user = userEvent.setup()
    session = asha
    open()
    await waitFor(() => expect(page()).toBeInTheDocument())
    await user.type(page()!, 'half an answer')

    session = nobody
    await user.click(screen.getByRole('button', { name: 'Load' }))
    const box = await screen.findByLabelText('Password for asha@glatt.com')
    expect(page()).toHaveValue('half an answer')

    await user.type(box, 'a made-up one')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(page()).toHaveValue('half an answer')
  })

  it('starts again when another tab signs in as someone else', async () => {
    session = asha
    open()
    await waitFor(() => expect(page()).toBeInTheDocument())

    session = { ...asha, user: { email: 'ben@glatt.com', name: 'Ben' } }
    window.dispatchEvent(new Event('visibilitychange'))
    await waitFor(() => expect(startAgain).toHaveBeenCalled())
    expect(page()).not.toBeInTheDocument()
  })

  it('offers another try when the server cannot be reached', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')))
    open()
    expect(
      await screen.findByRole('button', { name: 'Try again' }, { timeout: 4000 }),
    ).toBeInTheDocument()
  })
})
