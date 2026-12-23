import { useState, type ReactNode } from 'react'

import { Button } from './Button'
import { TextField } from './TextField'

interface PasswordFieldProps {
  label: string
  value: string
  onValueChange: (value: string) => void
  /** Tells a password manager whether to fill in the saved one or offer a new one. */
  autoComplete: 'current-password' | 'new-password'
  hint?: ReactNode
  minLength?: number
}

/** A password box that can be shown, so a typing mistake is seen before it is saved. */
export function PasswordField({ label, ...field }: PasswordFieldProps) {
  const [shown, setShown] = useState(false)
  return (
    <TextField
      {...field}
      label={label}
      type={shown ? 'text' : 'password'}
      required
      autoCapitalize="none"
      spellCheck={false}
      action={
        <Button
          variant="ghost"
          aria-pressed={shown}
          aria-label={`Show ${label.toLowerCase()}`}
          onClick={() => setShown((now) => !now)}
        >
          {shown ? 'Hide' : 'Show'}
        </Button>
      }
    />
  )
}
