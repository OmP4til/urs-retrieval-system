import { describe, expect, it } from 'vitest'

import { ApiError } from '@/api'

import { shouldRetry } from './queryClient'

describe('shouldRetry', () => {
  it('asks again when the server gave no answer or had a fault, three times at most', () => {
    expect(shouldRetry(0, new ApiError(0, 'unreachable'))).toBe(true)
    expect(shouldRetry(2, new ApiError(503, 'busy'))).toBe(true)
    expect(shouldRetry(3, new ApiError(503, 'busy'))).toBe(false)
  })

  it('takes a refusal as the answer', () => {
    for (const status of [401, 404, 422]) {
      expect(shouldRetry(0, new ApiError(status, 'no'))).toBe(false)
    }
  })
})
