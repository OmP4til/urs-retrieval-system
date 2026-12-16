import { useMutation, useQueryClient } from '@tanstack/react-query'

import { queryKeys, uploadDocument } from '@/api'

/** Send a file to the server. A new document changes the library, so refresh its list. */
export function useUploadDocument() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: uploadDocument,
    onSuccess: () =>
      Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.documents }),
        queryClient.invalidateQueries({ queryKey: queryKeys.profileOptions }),
      ]),
  })
}
