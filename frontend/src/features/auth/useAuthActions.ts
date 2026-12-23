import { useMutation, useQueryClient } from '@tanstack/react-query'

import { queryKeys, register, signIn, signOut, type Session } from '@/api'
import { startAgain } from '@/lib/page'

/** Signing in, creating an account and signing out, each keeping the known session up to date. */
export function useAuthActions() {
  const queryClient = useQueryClient()
  const remember = (session: Session) => {
    queryClient.setQueryData(queryKeys.session, session)
    // Whatever was refused or missed while signed out is asked for again.
    void queryClient.invalidateQueries({
      predicate: (query) => query.queryKey[0] !== queryKeys.session[0],
    })
  }

  return {
    signIn: useMutation({ mutationFn: signIn, onSuccess: remember }),
    register: useMutation({ mutationFn: register, onSuccess: remember }),
    // The page is loaded afresh, so nothing of this person's is left for the next one.
    signOut: useMutation({ mutationFn: signOut, onSuccess: startAgain }),
  }
}
