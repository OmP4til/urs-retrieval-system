import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useState } from 'react'

import {
  listResponses,
  openLiveUpdates,
  queryKeys,
  ResponseConflict,
  saveResponse,
  type LiveStatus,
  type ReviewerResponse,
} from '@/api'

/**
 * Put a response into a list, unless the list already has this one or a newer one.
 * The version check matters: a live event and a save's own answer can arrive in either order.
 */
export function upsertResponse(
  list: readonly ReviewerResponse[],
  incoming: ReviewerResponse,
): ReviewerResponse[] {
  const existing = list.find((r) => r.requirement_id === incoming.requirement_id)
  if (existing && existing.version >= incoming.version) return [...list]
  return [...list.filter((r) => r.requirement_id !== incoming.requirement_id), incoming]
}

export interface Responses {
  /** The saved response for a requirement, if anyone has written one. */
  get: (requirementId: number | null) => ReviewerResponse | undefined
  /**
   * Save a response. Rejects with a `ResponseConflict` if someone saved since
   * `basedOnVersion`; the conflicting version is also put into the cache.
   */
  save: (requirementId: number, text: string, basedOnVersion: number) => Promise<ReviewerResponse>
  /** True once the saved responses have loaded, so editing starts from the real state. */
  canSave: boolean
  liveStatus: LiveStatus
  loadError: string | null
  reload: () => void
}

/**
 * Everyone's responses to a document's requirements, kept up to date as people save.
 *
 * Loaded once, then changed by pushes from the server (a WebSocket per document) rather
 * than polling. After a dropped connection the list is refetched, since pushes sent
 * meanwhile are gone. `documentId` null means results with nothing to save against.
 */
export function useResponses(documentId: number | null, author: string): Responses {
  const queryClient = useQueryClient()
  const [liveStatus, setLiveStatus] = useState<LiveStatus>('connecting')

  const query = useQuery({
    queryKey: queryKeys.responses(documentId ?? -1),
    queryFn: () => listResponses(documentId ?? -1),
    enabled: documentId !== null,
    // Pushed changes keep it current; a stale-time refetch would only race them.
    staleTime: Infinity,
  })

  useEffect(() => {
    if (documentId === null) return
    const key = queryKeys.responses(documentId)

    return openLiveUpdates(documentId, {
      onStatus: setLiveStatus,
      onEvent: (event) => {
        if (event.type === 'resync') {
          void queryClient.invalidateQueries({ queryKey: key })
        } else {
          queryClient.setQueryData<ReviewerResponse[]>(key, (old) =>
            upsertResponse(old ?? [], event.response),
          )
          // A new version exists, so an open history panel for it is out of date.
          void queryClient.invalidateQueries({
            queryKey: queryKeys.responseHistory(documentId, event.response.requirement_id),
          })
        }
      },
    })
  }, [documentId, queryClient])

  const byRequirement = useMemo(
    () => new Map((query.data ?? []).map((r) => [r.requirement_id, r])),
    [query.data],
  )

  const get = useCallback(
    (requirementId: number | null) =>
      requirementId === null ? undefined : byRequirement.get(requirementId),
    [byRequirement],
  )

  const save = useCallback(
    async (requirementId: number, text: string, basedOnVersion: number) => {
      if (documentId === null) throw new Error('There is no document to save this against.')
      const key = queryKeys.responses(documentId)
      try {
        const saved = await saveResponse({
          documentId,
          requirementId,
          text,
          basedOnVersion,
          author,
        })
        queryClient.setQueryData<ReviewerResponse[]>(key, (old) => upsertResponse(old ?? [], saved))
        void queryClient.invalidateQueries({
          queryKey: queryKeys.responseHistory(documentId, requirementId),
        })
        return saved
      } catch (error) {
        if (error instanceof ResponseConflict) {
          // What is stored now is newer than what we have: learn it, then let the caller decide.
          queryClient.setQueryData<ReviewerResponse[]>(key, (old) =>
            upsertResponse(old ?? [], error.current),
          )
        }
        throw error
      }
    },
    [documentId, author, queryClient],
  )

  return {
    get,
    save,
    canSave: documentId !== null && query.isSuccess,
    liveStatus,
    loadError: query.isError ? query.error.message : null,
    reload: () => void query.refetch(),
  }
}
