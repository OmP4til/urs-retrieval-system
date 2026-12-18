import { useState } from 'react'

import { ResponseConflict, type ReviewerResponse } from '@/api'
import { Button } from '@/components/ui'
import { plainComment } from '@/lib/plainComment'

import styles from './UseCommentButton.module.css'
import type { Responses } from './useResponses'

interface UseCommentButtonProps {
  /** The comment as the table shows it. */
  comment: string
  requirementId: number
  saved: ReviewerResponse | undefined
  canSave: boolean
  onSave: Responses['save']
}

/**
 * Makes an earlier comment this requirement's response. It is saved like anything typed: it can
 * be edited in the response box, and an answer it replaces stays in that box's history.
 */
export function UseCommentButton({
  comment,
  requirementId,
  saved,
  canSave,
  onSave,
}: UseCommentButtonProps) {
  const text = plainComment(comment)
  const [phase, setPhase] = useState<'idle' | 'saving' | 'done'>('idle')
  const [failure, setFailure] = useState<string | null>(null)

  if (text === '' || (saved?.text === text && phase !== 'done')) return null

  async function use() {
    setPhase('saving')
    setFailure(null)
    try {
      await onSave(requirementId, text, saved?.version ?? 0)
      setPhase('done')
    } catch (error) {
      setPhase('idle')
      setFailure(
        error instanceof ResponseConflict
          ? 'Someone saved a response just now. Look at the box on the right first.'
          : error instanceof Error
            ? error.message
            : 'It could not be saved.',
      )
    }
  }

  return (
    <div className={styles.use}>
      {phase === 'done' ? (
        <span role="status">Saved as your response. You can edit it on the right.</span>
      ) : (
        <Button disabled={!canSave || phase === 'saving'} onClick={() => void use()}>
          {saved?.text ? 'Replace my response with this' : 'Use as my response'}
        </Button>
      )}
      {failure ? <span role="alert">{failure}</span> : null}
    </div>
  )
}
