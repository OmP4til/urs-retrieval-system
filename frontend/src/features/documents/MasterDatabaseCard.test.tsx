// @vitest-environment jsdom
import { screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '@/api'
import type * as Api from '@/api'
import { renderWithProviders } from '@/test/render'

import { MasterDatabaseCard } from './MasterDatabaseCard'

const api = vi.hoisted(() => ({ getMasterDatabase: vi.fn() }))

vi.mock('@/api', async (importOriginal) => ({
  ...(await importOriginal<typeof Api>()),
  getMasterDatabase: api.getMasterDatabase,
}))

const STATS = {
  available: true,
  total_requirements: 233,
  requirements_with_responses: 230,
  requirements_without_responses: 3,
  unique_deviation_ids: 233,
}

afterEach(() => api.getMasterDatabase.mockReset())

describe('MasterDatabaseCard', () => {
  it('shows how many requirements the workbook holds and how many are answered', async () => {
    api.getMasterDatabase.mockResolvedValue(STATS)
    renderWithProviders(<MasterDatabaseCard />)

    expect(await screen.findByText('233')).toBeInTheDocument()
    expect(screen.getByText('230')).toBeInTheDocument()
    expect(screen.getByText('Without responses')).toBeInTheDocument()
    expect(screen.getByText('3')).toBeInTheDocument()
  })

  it('tells the reader what matching does with the workbook', async () => {
    api.getMasterDatabase.mockResolvedValue(STATS)
    renderWithProviders(<MasterDatabaseCard />)
    expect(await screen.findByText(/checked against it first/)).toBeInTheDocument()
  })

  it('says so, instead of showing zeros, when the workbook cannot be read', async () => {
    api.getMasterDatabase.mockResolvedValue({
      ...STATS,
      available: false,
      total_requirements: 0,
      requirements_with_responses: 0,
      requirements_without_responses: 0,
      unique_deviation_ids: 0,
    })
    renderWithProviders(<MasterDatabaseCard />)

    expect(await screen.findByText(/not found or could not be read/)).toBeInTheDocument()
    expect(screen.queryByText('Total requirements')).not.toBeInTheDocument()
  })

  it('shows the server’s problem when the request fails', async () => {
    api.getMasterDatabase.mockRejectedValue(new ApiError(500, 'Something broke'))
    renderWithProviders(<MasterDatabaseCard />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Something broke')
  })
})
