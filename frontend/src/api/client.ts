/**
 * The one place the app calls `fetch`. Everything else goes through the functions
 * in this folder, so errors, URLs and parsing are handled once.
 */

/** A non-2xx answer. `detail` is the server's own explanation, safe to show a user. */
export class ApiError extends Error {
  readonly status: number
  readonly detail: string
  /** The parsed response body, for errors that carry more than a message (a 409's `current`). */
  readonly body: unknown

  constructor(status: number, detail: string, body: unknown = null) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
    this.body = body
  }
}

export const API_PREFIX = '/api'

/** The server's `{detail}` is a string, or (for validation errors) a list of problems. */
export function describeError(body: unknown, fallback: string): string {
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const { detail } = body
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item: unknown) =>
          typeof item === 'object' && item !== null && 'msg' in item ? String(item.msg) : '',
        )
        .filter(Boolean)
      if (messages.length > 0) return messages.join('; ')
    }
  }
  return fallback
}

async function readBody(response: Response): Promise<unknown> {
  const text = await response.text()
  if (text === '') return null
  try {
    return JSON.parse(text) as unknown
  } catch {
    return null
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_PREFIX}${path}`, init)
  } catch {
    throw new ApiError(0, 'Cannot reach the server. Is the API running?')
  }

  const body = await readBody(response)
  if (!response.ok) {
    throw new ApiError(
      response.status,
      describeError(body, `Request failed (${response.status})`),
      body,
    )
  }
  return body as T
}
