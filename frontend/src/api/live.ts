import type { LiveEvent, LiveStatus } from './types'

export interface LiveHandlers {
  onEvent: (event: LiveEvent) => void
  onStatus: (status: LiveStatus) => void
}

const FIRST_RETRY_MS = 1000
const MAX_RETRY_MS = 10_000

function liveUrl(documentId: number): string {
  const secure = window.location.protocol === 'https:'
  return `${secure ? 'wss' : 'ws'}://${window.location.host}/api/documents/${documentId}/live`
}

function parseEvent(data: unknown): LiveEvent | null {
  if (typeof data !== 'string') return null
  try {
    const value: unknown = JSON.parse(data)
    if (typeof value !== 'object' || value === null) return null
    const type = (value as { type?: unknown }).type
    return type === 'response_saved' || type === 'resync' ? (value as LiveEvent) : null
  } catch {
    return null
  }
}

/**
 * Watch a document for responses saved by anyone. Reconnects by itself, backing off from
 * one second to ten; after a reconnect it emits `resync`, because events sent while the
 * socket was down are gone. Returns a function that stops it.
 */
export function openLiveUpdates(documentId: number, handlers: LiveHandlers): () => void {
  let socket: WebSocket | null = null
  let retryTimer: ReturnType<typeof setTimeout> | undefined
  let retryDelay = FIRST_RETRY_MS
  let stopped = false
  let hasConnectedBefore = false

  function connect() {
    handlers.onStatus(hasConnectedBefore ? 'reconnecting' : 'connecting')
    const current = new WebSocket(liveUrl(documentId))
    socket = current

    current.onopen = () => {
      retryDelay = FIRST_RETRY_MS
      handlers.onStatus('live')
      // Anything saved while we were away was never delivered: ask for a refetch.
      if (hasConnectedBefore) handlers.onEvent({ type: 'resync' })
      hasConnectedBefore = true
    }
    current.onmessage = (message: MessageEvent) => {
      const event = parseEvent(message.data)
      if (event) handlers.onEvent(event)
    }
    current.onclose = () => {
      if (stopped) return
      handlers.onStatus('reconnecting')
      retryTimer = setTimeout(connect, retryDelay)
      retryDelay = Math.min(retryDelay * 2, MAX_RETRY_MS)
    }
  }

  connect()

  return () => {
    stopped = true
    clearTimeout(retryTimer)
    socket?.close()
  }
}
