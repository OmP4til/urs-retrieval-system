import { useQuery } from '@tanstack/react-query'

import { getSession, queryKeys } from '@/api'

/**
 * Who is signed in. Asked again whenever the window is returned to, because another tab of the
 * same browser may have signed out or signed in as someone else.
 */
export function useSession() {
  return useQuery({
    queryKey: queryKeys.session,
    queryFn: getSession,
    staleTime: Infinity,
    // Nothing can be shown until this answers, so say soon that it does not.
    retry: 1,
    refetchOnWindowFocus: 'always',
  })
}
