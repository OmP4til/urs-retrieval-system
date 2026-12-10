// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'

import { useAuthorName } from './useAuthorName'

beforeEach(() => window.localStorage.clear())

describe('useAuthorName', () => {
  it('starts empty', () => {
    const { result } = renderHook(() => useAuthorName())
    expect(result.current[0]).toBe('')
  })

  it('remembers the name across visits', () => {
    const first = renderHook(() => useAuthorName())
    act(() => first.result.current[1]('Asha Patel'))
    first.unmount()

    expect(renderHook(() => useAuthorName()).result.current[0]).toBe('Asha Patel')
  })

  it('keeps a name to the length the server accepts', () => {
    const { result } = renderHook(() => useAuthorName())
    act(() => result.current[1]('x'.repeat(250)))
    expect(result.current[0]).toHaveLength(100)
  })

  it('ignores a stored value that is not text', () => {
    window.localStorage.setItem('urs.authorName', '{"oops":1}')
    expect(renderHook(() => useAuthorName()).result.current[0]).toBe('')
  })
})
