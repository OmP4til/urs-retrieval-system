import { useId } from 'react'

import styles from './AuthorField.module.css'

interface AuthorFieldProps {
  value: string
  onChange: (name: string) => void
}

/** Where a reviewer says what name to put beside their responses. */
export function AuthorField({ value, onChange }: AuthorFieldProps) {
  const inputId = useId()
  const hintId = useId()
  return (
    <div className={styles.field}>
      <label htmlFor={inputId} className={styles.label}>
        Your name
      </label>
      <input
        id={inputId}
        className={styles.input}
        type="text"
        maxLength={100}
        autoComplete="name"
        placeholder="Shown beside responses you save"
        value={value}
        aria-describedby={hintId}
        onChange={(event) => onChange(event.target.value)}
      />
      <span id={hintId} className={styles.hint}>
        There is no login, so this is only a label.
      </span>
    </div>
  )
}
