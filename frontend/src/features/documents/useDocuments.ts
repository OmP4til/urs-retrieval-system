import { useQuery } from '@tanstack/react-query'

import { listDocuments, queryKeys } from '@/api'

/** Every stored document with its requirement count, newest first. */
export function useDocuments() {
  return useQuery({ queryKey: queryKeys.documents, queryFn: listDocuments })
}
