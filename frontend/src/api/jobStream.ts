import { jobEventsUrl } from './jobs'
import type { Job } from './types'

export interface JobStreamHandlers {
  /** The job changed. */
  onUpdate: (job: Job) => void
  /** The job reached a final state; the stream is closed. */
  onFinish: (job: Job) => void
}

/** Follow a job over server-sent events. Returns a function that stops listening. */
export function subscribeToJob(jobId: number, handlers: JobStreamHandlers): () => void {
  const source = new EventSource(jobEventsUrl(jobId))
  // addEventListener hands us a MessageEvent whose data is `any`; it is the JSON text the server sent.
  const read = (event: MessageEvent) => JSON.parse(String(event.data)) as Job

  source.addEventListener('progress', (event) => handlers.onUpdate(read(event)))
  const finish = (event: MessageEvent) => {
    handlers.onFinish(read(event))
    // A closed stream would otherwise be reopened by the browser, forever.
    source.close()
  }
  source.addEventListener('done', finish)
  source.addEventListener('failed', finish)

  return () => source.close()
}
