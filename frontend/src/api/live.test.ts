import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { FakeWebSocket } from '@/test/fakeWebSocket'

import { openLiveUpdates } from './live'
import type { LiveEvent, LiveStatus, ReviewerResponse } from './types'

const response: ReviewerResponse = {
  requirement_id: 7,
  document_id: 5,
  text: 'Pushed',
  author: 'Asha',
  version: 2,
  updated_at: null,
}

function start() {
  const events: LiveEvent[] = []
  const statuses: LiveStatus[] = []
  const stop = openLiveUpdates(5, {
    onEvent: (event) => events.push(event),
    onStatus: (status) => statuses.push(status),
  })
  return { events, statuses, stop }
}

beforeEach(() => {
  vi.useFakeTimers()
  FakeWebSocket.reset()
  vi.stubGlobal('WebSocket', FakeWebSocket)
  vi.stubGlobal('window', { location: { protocol: 'http:', host: 'localhost:8000' } })
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('openLiveUpdates', () => {
  it('connects to the document’s live socket on the same host', () => {
    start()
    expect(FakeWebSocket.latest.url).toBe('ws://localhost:8000/api/documents/5/live')
  })

  it('uses wss when the page is on https', () => {
    vi.stubGlobal('window', { location: { protocol: 'https:', host: 'urs.example.com' } })
    start()
    expect(FakeWebSocket.latest.url).toBe('wss://urs.example.com/api/documents/5/live')
  })

  it('reports connecting, then live', () => {
    const { statuses } = start()
    expect(statuses).toEqual(['connecting'])
    FakeWebSocket.latest.open()
    expect(statuses).toEqual(['connecting', 'live'])
  })

  it('passes saved-response events to the caller', () => {
    const { events } = start()
    FakeWebSocket.latest.open()
    FakeWebSocket.latest.send({ type: 'response_saved', document_id: 5, response })
    expect(events).toEqual([{ type: 'response_saved', document_id: 5, response }])
  })

  it('ignores messages it does not understand', () => {
    const { events } = start()
    FakeWebSocket.latest.open()
    FakeWebSocket.latest.send('not json')
    FakeWebSocket.latest.send({ type: 'something_else' })
    FakeWebSocket.latest.send('42')
    FakeWebSocket.latest.send(null)
    expect(events).toEqual([])
  })

  it('reconnects after a drop, backing off, and asks for a resync once back', () => {
    const { events, statuses } = start()
    FakeWebSocket.latest.open()
    FakeWebSocket.latest.drop()
    expect(statuses.at(-1)).toBe('reconnecting')
    expect(FakeWebSocket.instances).toHaveLength(1) // not yet: waiting to retry

    vi.advanceTimersByTime(1000)
    expect(FakeWebSocket.instances).toHaveLength(2)
    FakeWebSocket.latest.open()

    expect(statuses.at(-1)).toBe('live')
    expect(events).toEqual([{ type: 'resync' }]) // events sent while away are gone
  })

  it('does not ask for a resync on the very first connection', () => {
    const { events } = start()
    FakeWebSocket.latest.open()
    expect(events).toEqual([])
  })

  it('doubles the wait after each failed attempt, up to ten seconds', () => {
    start()
    const waits: number[] = []
    for (let attempt = 0; attempt < 6; attempt++) {
      const before = FakeWebSocket.instances.length
      FakeWebSocket.latest.drop()
      let waited = 0
      while (FakeWebSocket.instances.length === before) {
        vi.advanceTimersByTime(250)
        waited += 250
      }
      waits.push(waited)
    }
    expect(waits).toEqual([1000, 2000, 4000, 8000, 10000, 10000])
  })

  it('goes back to the short wait after a successful connection', () => {
    start()
    FakeWebSocket.latest.drop()
    vi.advanceTimersByTime(1000) // retry 1
    FakeWebSocket.latest.drop()
    vi.advanceTimersByTime(2000) // retry 2, a longer wait
    FakeWebSocket.latest.open() // success resets the backoff
    FakeWebSocket.latest.drop()
    const before = FakeWebSocket.instances.length
    vi.advanceTimersByTime(1000)
    expect(FakeWebSocket.instances.length).toBe(before + 1)
  })

  it('stops for good when asked: closes the socket and never retries', () => {
    const { stop } = start()
    FakeWebSocket.latest.open()
    stop()
    expect(FakeWebSocket.latest.closedByClient).toBe(true)
    vi.advanceTimersByTime(60_000)
    expect(FakeWebSocket.instances).toHaveLength(1)
  })

  it('does not reconnect if stopped while waiting to retry', () => {
    const { stop } = start()
    FakeWebSocket.latest.drop()
    stop()
    vi.advanceTimersByTime(60_000)
    expect(FakeWebSocket.instances).toHaveLength(1)
  })
})
