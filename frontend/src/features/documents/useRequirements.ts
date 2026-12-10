import { useInfiniteQuery } from '@tanstack/react-query'

import { getRequirements, queryKeys } from '@/api'

export const REQUIREMENTS_PAGE_SIZE = 50

/** A document's requirements, fetched a page at a time as the reader asks for more. */
export function useRequirements(documentId: number, onlyCommented: boolean) {
  return useInfiniteQuery({
    queryKey: queryKeys.requirements(documentId, onlyCommented),
    queryFn: ({ pageParam }) =>
      getRequirements(documentId, {
        onlyCommented,
        limit: REQUIREMENTS_PAGE_SIZE,
        offset: pageParam,
      }),
    initialPageParam: 0,
    // A full page means there may be more; a short one is the last.
    getNextPageParam: (lastPage, pages) =>
      lastPage.length === REQUIREMENTS_PAGE_SIZE
        ? pages.length * REQUIREMENTS_PAGE_SIZE
        : undefined,
  })
}
