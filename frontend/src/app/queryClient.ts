import { QueryClient } from '@tanstack/react-query'

import { ApiError } from '@/api'

/** Worth asking again: no answer, or a server fault. A refusal (4xx) would only be repeated. */
export function shouldRetry(failures: number, error: Error): boolean {
  const refused = error instanceof ApiError && error.status >= 400 && error.status < 500
  return !refused && failures < 3
}

/**
 * Server data is cached for a few seconds so moving between pages is instant, and
 * is not refetched just because the window regained focus: a job's progress already
 * arrives by push, and documents change only when someone uploads.
 */
export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { staleTime: 10_000, refetchOnWindowFocus: false, retry: shouldRetry },
    },
  })
}
