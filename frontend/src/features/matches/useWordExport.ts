import { useQuery } from '@tanstack/react-query'

import { getWordExport, queryKeys, type WordExportStyle } from '@/api'

/**
 * What the Word download would do. Asked for only while the card is open, and never kept: the
 * answer depends on the responses typed a moment ago, so it is read again each time it is opened.
 */
export function useWordExport(documentId: number, style: WordExportStyle, open: boolean) {
  return useQuery({
    queryKey: queryKeys.wordExport(documentId, style),
    queryFn: () => getWordExport(documentId, style),
    enabled: open,
    staleTime: 0,
    gcTime: 0,
  })
}
