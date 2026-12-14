// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { usePreviewSource } from './usePreviewSource'

const create = vi.fn()
const revoke = vi.fn()

beforeEach(() => {
  create.mockReset().mockImplementation(() => `blob:${create.mock.calls.length}`)
  revoke.mockReset()
  Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke })
})

afterEach(() => vi.restoreAllMocks())

describe('usePreviewSource', () => {
  it('makes an address for a PDF, typed as a PDF even when the file has no type', () => {
    const { result } = renderHook(() => usePreviewSource())
    act(() => result.current.choose(new File(['%PDF'], 'URS.pdf')))

    expect(result.current.source?.url).toBe('blob:1')
    const made = create.mock.calls[0]?.[0] as Blob
    expect(made.type).toBe('application/pdf')
  })

  it('makes no address for a Word file, which is drawn from the file itself', () => {
    const { result } = renderHook(() => usePreviewSource())
    act(() => result.current.choose(new File(['x'], 'URS.docx')))

    expect(result.current.source?.file.name).toBe('URS.docx')
    expect(result.current.source?.url).toBeNull()
    expect(create).not.toHaveBeenCalled()
  })

  it('gives the old address back when the file changes or is cleared', () => {
    const { result } = renderHook(() => usePreviewSource())
    act(() => result.current.choose(new File(['%PDF'], 'a.pdf')))
    act(() => result.current.choose(new File(['%PDF'], 'b.pdf')))
    expect(revoke).toHaveBeenCalledWith('blob:1')

    act(() => result.current.choose(null))
    expect(revoke).toHaveBeenCalledWith('blob:2')
    expect(result.current.source).toBeNull()
  })

  it('gives the address back when the page goes away', () => {
    const { result, unmount } = renderHook(() => usePreviewSource())
    act(() => result.current.choose(new File(['%PDF'], 'a.pdf')))
    unmount()
    expect(revoke).toHaveBeenCalledWith('blob:1')
  })
})
