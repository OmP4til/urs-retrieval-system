import { useQuery } from '@tanstack/react-query'

import { getHealth, queryKeys } from '@/api'

const CHECK_EVERY_MS = 30_000

/** The API's own view of whether its databases answer; re-checked while the app is open. */
export function useHealth() {
  return useQuery({
    queryKey: queryKeys.health,
    queryFn: getHealth,
    refetchInterval: CHECK_EVERY_MS,
    retry: false,
  })
}
