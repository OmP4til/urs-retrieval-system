import { useId, type InputHTMLAttributes, type ReactNode } from 'react'

import styles from './TextField.module.css'

interface TextFieldProps extends Omit<InputHTMLAttributes<HTMLInputElement>, 'id' | 'onChange'> {
  label: string
  value: string
  onValueChange: (value: string) => void
  /** A line under the box saying what is expected. */
  hint?: ReactNode
  /** Sits inside the box at its right-hand end: a show/hide button. */
  action?: ReactNode
}

/** A labelled one-line text box with an optional hint. */
export function TextField({ label, value, onValueChange, hint, action, ...input }: TextFieldProps) {
  const inputId = useId()
  const hintId = useId()
  return (
    <div className={styles.field}>
      <label htmlFor={inputId} className={styles.label}>
        {label}
      </label>
      <div className={styles.box}>
        <input
          {...input}
          id={inputId}
          className={styles.input}
          value={value}
          aria-describedby={hint ? hintId : undefined}
          onChange={(event) => onValueChange(event.target.value)}
        />
        {action}
      </div>
      {hint ? (
        <p id={hintId} className={styles.hint}>
          {hint}
        </p>
      ) : null}
    </div>
  )
}
