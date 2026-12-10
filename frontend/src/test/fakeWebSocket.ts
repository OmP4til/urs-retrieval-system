/**
 * A stand-in for the browser's WebSocket, so a test can open, message and drop connections
 * on demand. jsdom's own WebSocket would try to reach a real server.
 */
export class FakeWebSocket {
  static instances: FakeWebSocket[] = []

  readonly url: string
  closedByClient = false
  onopen: (() => void) | null = null
  onmessage: ((event: MessageEvent) => void) | null = null
  onclose: (() => void) | null = null

  constructor(url: string) {
    this.url = url
    FakeWebSocket.instances.push(this)
  }

  /** The connection is established. */
  open(): void {
    this.onopen?.()
  }

  /** The server sends something. */
  send(data: unknown): void {
    this.onmessage?.(
      new MessageEvent('message', { data: typeof data === 'string' ? data : JSON.stringify(data) }),
    )
  }

  /** The connection drops (server restart, network). */
  drop(): void {
    this.onclose?.()
  }

  close(): void {
    this.closedByClient = true
    this.onclose?.()
  }

  static get latest(): FakeWebSocket {
    const socket = FakeWebSocket.instances.at(-1)
    if (!socket) throw new Error('no WebSocket has been opened')
    return socket
  }

  static reset(): void {
    FakeWebSocket.instances = []
  }
}
