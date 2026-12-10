import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect } from 'react'

import { getJob, isTerminal, queryKeys, subscribeToJob } from '@/api'

/** How often to re-check an unfinished job if its live stream is blocked or has dropped. */
const SAFETY_POLL_MS = 5000

/**
 * A job's current state, kept fresh while it is unfinished.
 *
 * The server pushes changes over a server-sent event stream; each one is written
 * straight into the query cache, so every component showing this job updates at
 * once. A slow poll backs that up in case the stream cannot connect. Both stop as
 * soon as the job reaches a final state.
 */
export function useJob(jobId: number) {
  const queryClient = useQueryClient()

  const query = useQuery({
    queryKey: queryKeys.job(jobId),
    queryFn: () => getJob(jobId),
    retry: false,
    refetchInterval: (q) => {
      const status = q.state.data?.status
      return status && !isTerminal(status) ? SAFETY_POLL_MS : false
    },
  })

  const unfinished = query.data !== undefined && !isTerminal(query.data.status)

  useEffect(() => {
    if (!unfinished) return

    return subscribeToJob(jobId, {
      onUpdate: (job) => queryClient.setQueryData(queryKeys.job(jobId), job),
      onFinish: (job) => {
        queryClient.setQueryData(queryKeys.job(jobId), job)
        void queryClient.invalidateQueries({ queryKey: queryKeys.jobResult(jobId) })
      },
    })
  }, [jobId, unfinished, queryClient])

  return query
}
