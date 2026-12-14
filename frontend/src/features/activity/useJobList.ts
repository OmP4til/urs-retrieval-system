import { useQuery } from '@tanstack/react-query'

import { isTerminal, listJobs, queryKeys } from '@/api'

/** How often to look again while something is still queued or running. */
const REFRESH_MS = 5000

/** Recent uploads and matches, newest first. Refreshes itself while any of them is unfinished. */
export function useJobList() {
  return useQuery({
    queryKey: queryKeys.jobList,
    queryFn: listJobs,
    refetchInterval: (query) =>
      query.state.data?.some((job) => !isTerminal(job.status)) ? REFRESH_MS : false,
  })
}
