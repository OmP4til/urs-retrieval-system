import { describe, expect, it } from 'vitest'

import { readJson, writeJson, type KeyValueStore } from './storage'

function memoryStore(initial: Record<string, string> = {}): KeyValueStore & {
  data: Record<string, string>
} {
  const data = { ...initial }
  return {
    data,
    getItem: (key) => data[key] ?? null,
    setItem: (key, value) => {
      data[key] = value
    },
  }
}

const isStringMap = (value: unknown): value is Record<string, string> =>
  typeof value === 'object' &&
  value !== null &&
  Object.values(value).every((item) => typeof item === 'string')

describe('readJson', () => {
  it('returns a stored value that passes validation', () => {
    const store = memoryStore({ k: '{"a":"x"}' })
    expect(readJson('k', {}, isStringMap, store)).toEqual({ a: 'x' })
  })

  it('returns the fallback when the key is missing', () => {
    expect(readJson('k', { none: 'yet' }, isStringMap, memoryStore())).toEqual({ none: 'yet' })
  })

  it('returns the fallback for corrupt JSON', () => {
    expect(readJson('k', {}, isStringMap, memoryStore({ k: '{not json' }))).toEqual({})
  })

  it('returns the fallback when the value is the wrong shape', () => {
    expect(readJson('k', {}, isStringMap, memoryStore({ k: '{"a":42}' }))).toEqual({})
  })

  it('returns the fallback when there is no store at all', () => {
    expect(readJson('k', { fb: '1' }, isStringMap, null)).toEqual({ fb: '1' })
  })

  it('returns the fallback when the store throws', () => {
    const broken: KeyValueStore = {
      getItem: () => {
        throw new Error('blocked')
      },
      setItem: () => undefined,
    }
    expect(readJson('k', {}, isStringMap, broken)).toEqual({})
  })
})

describe('writeJson', () => {
  it('saves JSON and reports success', () => {
    const store = memoryStore()
    expect(writeJson('k', { a: 'x' }, store)).toBe(true)
    expect(store.data.k).toBe('{"a":"x"}')
  })

  it('reports failure instead of throwing when the store is full or missing', () => {
    const full: KeyValueStore = {
      getItem: () => null,
      setItem: () => {
        throw new Error('quota')
      },
    }
    expect(writeJson('k', {}, full)).toBe(false)
    expect(writeJson('k', {}, null)).toBe(false)
  })
})
