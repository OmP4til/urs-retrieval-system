import { QueryClient } from '@tanstack/react-query'

/**
 * Server data is cached for a few seconds so moving between pages is instant, and
 * is not refetched just because the window regained focus: a job's progress already
 * arrives by push, and documents change only when someone uploads.
 */
export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { staleTime: 10_000, refetchOnWindowFocus: false },
    },
  })
}
