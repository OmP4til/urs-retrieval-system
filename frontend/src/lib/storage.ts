/**
 * Small, failure-tolerant wrapper over localStorage.
 *
 * Browser storage can be missing or throw (private windows, blocked site data),
 * and what it holds can be stale or hand-edited. Every read therefore falls back
 * to a default, and every write is best-effort. Nothing here is the source of
 * truth for anything that must not be lost.
 */

export interface KeyValueStore {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
}

function defaultStore(): KeyValueStore | null {
  try {
    return typeof window === 'undefined' ? null : window.localStorage
  } catch {
    return null
  }
}

/** Read a JSON value, or `fallback` if it is missing, unreadable or the store is unavailable. */
export function readJson<T>(
  key: string,
  fallback: T,
  isValid: (value: unknown) => value is T,
  store: KeyValueStore | null = defaultStore(),
): T {
  try {
    const raw = store?.getItem(key)
    if (typeof raw !== 'string') return fallback
    const value: unknown = JSON.parse(raw)
    return isValid(value) ? value : fallback
  } catch {
    return fallback
  }
}

/** Write a JSON value. Returns false if it could not be saved. */
export function writeJson(
  key: string,
  value: unknown,
  store: KeyValueStore | null = defaultStore(),
): boolean {
  try {
    if (!store) return false
    store.setItem(key, JSON.stringify(value))
    return true
  } catch {
    return false
  }
}
