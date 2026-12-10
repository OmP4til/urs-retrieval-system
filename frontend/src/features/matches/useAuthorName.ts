import { useState } from 'react'

import { readJson, writeJson } from '@/lib/storage'

const KEY = 'urs.authorName'
const MAX_LENGTH = 100

const isString = (value: unknown): value is string => typeof value === 'string'

/**
 * The name shown beside the responses this person saves, remembered in this browser.
 * There is no login, so it is a label the person chooses, not proof of who they are.
 */
export function useAuthorName(): [string, (name: string) => void] {
  const [name, setName] = useState(() => readJson(KEY, '', isString))

  function update(next: string) {
    const limited = next.slice(0, MAX_LENGTH)
    setName(limited)
    writeJson(KEY, limited)
  }

  return [name, update]
}
