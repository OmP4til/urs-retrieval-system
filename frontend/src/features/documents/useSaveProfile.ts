import { useMutation, useQueryClient } from '@tanstack/react-query'

import { queryKeys, saveDocumentProfile } from '@/api'

/** Save a document's customer and machine types, then refresh what shows them. */
export function useSaveProfile() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: saveDocumentProfile,
    onSuccess: () =>
      Promise.all([
        // Only the list itself: each document's requirements have not changed.
        queryClient.invalidateQueries({ queryKey: queryKeys.documents, exact: true }),
        queryClient.invalidateQueries({ queryKey: queryKeys.profileOptions }),
      ]),
  })
}
