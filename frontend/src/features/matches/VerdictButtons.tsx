import type { VerdictKind } from '@/api'
import { cx } from '@/lib/cx'

import styles from './VerdictButtons.module.css'

interface VerdictButtonsProps {
  /** Names the row, so each button announces which requirement it is about. */
  subject: string
  verdict: VerdictKind | undefined
  disabled: boolean
  /** Pressing the verdict already given withdraws it (`cleared`). */
  onMark: (verdict: VerdictKind | 'cleared') => void
}

/** "Correct" and "Wrong" for one match. Each is a toggle: press again to take it back. */
export function VerdictButtons({ subject, verdict, disabled, onMark }: VerdictButtonsProps) {
  return (
    <div className={styles.group} role="group" aria-label={`Is this match right? ${subject}`}>
      <button
        type="button"
        className={cx(styles.choice, styles.correct)}
        aria-pressed={verdict === 'correct'}
        aria-label={`Mark correct: ${subject}`}
        disabled={disabled}
        onClick={() => onMark(verdict === 'correct' ? 'cleared' : 'correct')}
      >
        <span aria-hidden="true">✓</span> Correct
      </button>
      <button
        type="button"
        className={cx(styles.choice, styles.wrong)}
        aria-pressed={verdict === 'incorrect'}
        aria-label={`Mark wrong: ${subject}`}
        disabled={disabled}
        onClick={() => onMark(verdict === 'incorrect' ? 'cleared' : 'incorrect')}
      >
        <span aria-hidden="true">✗</span> Wrong
      </button>
    </div>
  )
}
