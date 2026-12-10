import { useQuery } from '@tanstack/react-query'

import { getJobResult, queryKeys } from '@/api'

/** A finished job's result. Only requested once the job has succeeded: before that there is none. */
export function useJobResult(jobId: number, enabled: boolean) {
  return useQuery({
    queryKey: queryKeys.jobResult(jobId),
    queryFn: () => getJobResult(jobId),
    enabled,
    retry: false,
    // A result never changes once written.
    staleTime: Infinity,
  })
}
