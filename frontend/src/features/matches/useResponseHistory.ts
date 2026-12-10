import { useQuery } from '@tanstack/react-query'

import { getResponseHistory, queryKeys } from '@/api'

/** Every saved version of one response, newest first. Kept fresh by `useResponses`, which invalidates it on saves. */
export function useResponseHistory(documentId: number, requirementId: number) {
  return useQuery({
    queryKey: queryKeys.responseHistory(documentId, requirementId),
    queryFn: () => getResponseHistory(documentId, requirementId),
  })
}
