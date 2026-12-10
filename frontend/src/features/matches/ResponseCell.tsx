import { useEffect, useRef, useState } from 'react'

import { ResponseConflict, type ReviewerResponse } from '@/api'
import { Button } from '@/components/ui'
import { formatTime } from '@/lib/format'

import { ResponseHistory } from './ResponseHistory'
import styles from './ResponseCell.module.css'

/** Saving waits this long after the last keystroke, and happens at once when the box loses focus. */
export const SAVE_AFTER_IDLE_MS = 1200

interface Draft {
  text: string
  /** The version of the response this edit started from; 0 if none was saved. */
  baseVersion: number
}

type Phase = 'idle' | 'saving' | 'saved' | 'failed'

interface ResponseCellProps {
  requirementId: number | null
  /** Names the box for assistive technology: "Deviations / Response for: <requirement>". */
  label: string
  /** What shows until someone saves something (the master database's answer, or nothing). */
  defaultText: string
  /** What is stored on the server now, kept current by live updates. */
  saved: ReviewerResponse | undefined
  /** False while the saved responses are loading, or when there is no document to save against. */
  canSave: boolean
  onSave: (requirementId: number, text: string, basedOnVersion: number) => Promise<ReviewerResponse>
}

/**
 * One reviewer response box.
 *
 * What you see is your unsaved edit if you have one, otherwise what is stored, otherwise
 * the default. An edit remembers the version it started from; the server refuses to save
 * it if someone else has saved since, and the cell then shows both versions and lets the
 * reviewer keep theirs or take the other.
 */
export function ResponseCell({
  requirementId,
  label,
  defaultText,
  saved,
  canSave,
  onSave,
}: ResponseCellProps) {
  const [draft, setDraft] = useState<Draft | null>(null)
  const [phase, setPhase] = useState<Phase>('idle')
  const [failure, setFailure] = useState<string | null>(null)
  const [conflict, setConflict] = useState<ReviewerResponse | null>(null)
  const [historyOpen, setHistoryOpen] = useState(false)

  // The latest edit and whether a save is running, for the timer and the save loop. They
  // change in event handlers only, never during render.
  const latest = useRef<Draft | null>(null)
  const saving = useRef(false)
  // A conflict is waiting for the reviewer's choice. Nothing may be sent until they make
  // it, or the stale edit would be re-sent (and refused again) the moment focus leaves the box.
  const awaitingChoice = useRef(false)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  // Always the newest `flush`, so a timer or the unmount cleanup never acts on stale values.
  const flushLatest = useRef<() => Promise<void>>(() => Promise.resolve())

  const editable = canSave && requirementId !== null
  const stored = saved?.text ?? defaultText
  const shown = draft?.text ?? stored

  async function flush() {
    clearTimeout(timer.current)
    if (saving.current || awaitingChoice.current || requirementId === null) return
    const attempt = latest.current
    if (!attempt) return

    if (attempt.text === stored && attempt.baseVersion === (saved?.version ?? 0)) {
      latest.current = null // typed back to what is already there
      setDraft(null)
      return
    }

    saving.current = true
    setPhase('saving')
    setFailure(null)
    try {
      const result = await onSave(requirementId, attempt.text, attempt.baseVersion)
      if (latest.current === attempt) {
        latest.current = null
        setDraft(null)
      } else if (latest.current) {
        // Typed more while this was saving: the next save builds on this one.
        latest.current = { ...latest.current, baseVersion: result.version }
        setDraft(latest.current)
        timer.current = setTimeout(() => void flushLatest.current(), SAVE_AFTER_IDLE_MS)
      }
      setPhase('saved')
    } catch (error) {
      if (error instanceof ResponseConflict) {
        awaitingChoice.current = true
        setConflict(error.current)
        setPhase('idle')
      } else {
        setFailure(error instanceof Error ? error.message : 'The response could not be saved.')
        setPhase('failed')
      }
    } finally {
      saving.current = false
    }
  }

  function handleChange(text: string) {
    const next: Draft = { text, baseVersion: latest.current?.baseVersion ?? saved?.version ?? 0 }
    latest.current = next
    setDraft(next)
    setPhase('idle')
    clearTimeout(timer.current)
    timer.current = setTimeout(() => void flushLatest.current(), SAVE_AFTER_IDLE_MS)
  }

  /** Bring an old version's text back: it is saved as a new version on top of the current one. */
  function restore(text: string) {
    if (!editable || awaitingChoice.current) return
    const next: Draft = { text, baseVersion: saved?.version ?? 0 }
    latest.current = next
    setDraft(next)
    setPhase('idle')
    void flush()
  }

  function keepTheirs() {
    awaitingChoice.current = false
    latest.current = null
    setDraft(null)
    setConflict(null)
    setPhase('idle')
  }

  function overwriteWithMine() {
    if (!latest.current || !conflict) return
    awaitingChoice.current = false
    latest.current = { ...latest.current, baseVersion: conflict.version }
    setDraft(latest.current)
    setConflict(null)
    void flush()
  }

  useEffect(() => {
    flushLatest.current = flush
  })

  // Leaving the page with a half-typed response must not lose it.
  useEffect(() => {
    return () => {
      clearTimeout(timer.current)
      if (latest.current && !saving.current) void flushLatest.current()
    }
  }, [])

  let caption = ''
  if (draft && phase !== 'saving') caption = 'Unsaved changes'
  else if (phase === 'saving') caption = 'Saving…'
  else if (phase === 'saved') caption = `Saved${saved?.author ? ` by ${saved.author}` : ''}`
  else if (saved) {
    const time = formatTime(saved.updated_at)
    caption = `Saved by ${saved.author ?? 'someone'}${time ? ` at ${time}` : ''}`
  } else if (requirementId === null) {
    caption = 'Cannot be saved: run the match again to enable saving.'
  }

  return (
    <div className={styles.cell}>
      <textarea
        className={styles.box}
        rows={3}
        value={shown}
        readOnly={!editable}
        aria-label={label}
        aria-invalid={failure !== null}
        onChange={(event) => handleChange(event.target.value)}
        onBlur={() => void flush()}
      />

      <div className={styles.captionRow}>
        <p className={styles.caption} aria-live="polite">
          {caption}
        </p>
        {saved ? (
          <Button
            variant="ghost"
            className={styles.historyButton}
            aria-expanded={historyOpen}
            onClick={() => setHistoryOpen((open) => !open)}
          >
            {historyOpen ? 'Hide history' : 'History'}
          </Button>
        ) : null}
      </div>

      {failure ? (
        <p className={styles.failure} role="alert">
          {failure}{' '}
          <Button variant="ghost" onClick={() => void flush()}>
            Try again
          </Button>
        </p>
      ) : null}

      {conflict ? (
        <div className={styles.conflict} role="alert">
          <p>
            <strong>{conflict.author ?? 'Someone'}</strong> saved a different answer while you were
            editing:
          </p>
          <blockquote className={styles.theirs}>{conflict.text || '(empty)'}</blockquote>
          <div className={styles.choices}>
            <Button onClick={keepTheirs}>Use theirs</Button>
            <Button variant="primary" onClick={overwriteWithMine}>
              Overwrite with mine
            </Button>
          </div>
          <p className={styles.note}>Whichever you choose, the other stays in the history.</p>
        </div>
      ) : null}

      {historyOpen && saved ? (
        <ResponseHistory
          documentId={saved.document_id}
          requirementId={saved.requirement_id}
          currentVersion={saved.version}
          canRestore={editable}
          onRestore={restore}
        />
      ) : null}
    </div>
  )
}
