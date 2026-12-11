// @vitest-environment jsdom
import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Link, Route, Routes } from 'react-router-dom'
import { describe, expect, it } from 'vitest'

import { renderWithProviders } from '@/test/render'

import { AppShell } from './AppShell'

function Pages() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/" element={<Link to="/documents">Go to documents</Link>} />
        <Route path="/documents" element={<Link to="/documents/7">Open document</Link>} />
        <Route path="/documents/:id" element={<p>One document</p>} />
        <Route path="/jobs/:id" element={<p>One job</p>} />
      </Route>
    </Routes>
  )
}

describe('the Back button', () => {
  it('is not on the upload page, where everything starts', () => {
    renderWithProviders(<Pages />, { route: '/' })
    expect(screen.queryByRole('button', { name: /back/i })).toBeNull()
  })

  it('returns to the page the person came from', async () => {
    const user = userEvent.setup()
    renderWithProviders(<Pages />, { route: '/' })

    await user.click(screen.getByRole('link', { name: 'Go to documents' }))
    await user.click(screen.getByRole('link', { name: 'Open document' }))
    expect(screen.getByText('One document')).toBeTruthy()

    await user.click(screen.getByRole('button', { name: /back/i }))
    expect(screen.getByRole('link', { name: 'Open document' })).toBeTruthy()

    await user.click(screen.getByRole('button', { name: /back/i }))
    expect(screen.getByRole('link', { name: 'Go to documents' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /back/i })).toBeNull()
  })

  it('takes a document opened directly to the documents list', async () => {
    const user = userEvent.setup()
    renderWithProviders(<Pages />, { route: '/documents/7' })

    await user.click(screen.getByRole('button', { name: /back/i }))
    expect(screen.getByRole('link', { name: 'Open document' })).toBeTruthy()
  })

  it('takes a job opened directly to the upload page', async () => {
    const user = userEvent.setup()
    renderWithProviders(<Pages />, { route: '/jobs/3' })

    await user.click(screen.getByRole('button', { name: /back/i }))
    expect(screen.getByRole('link', { name: 'Go to documents' })).toBeTruthy()
  })
})
