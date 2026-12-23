import { useState, type FormEvent } from 'react'

import { Button, ErrorBanner, PasswordField, TextField } from '@/components/ui'

import styles from './form.module.css'
import { useAuthActions } from './useAuthActions'

export function SignInForm({ emailDomain }: { emailDomain: string }) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const { signIn: action } = useAuthActions()

  function submit(event: FormEvent) {
    event.preventDefault()
    action.mutate({ email, password })
  }

  return (
    <form className={styles.form} onSubmit={submit}>
      <TextField
        label="Work email"
        type="email"
        value={email}
        onValueChange={setEmail}
        placeholder={`you@${emailDomain}`}
        autoComplete="username"
        required
      />
      <PasswordField
        label="Password"
        value={password}
        onValueChange={setPassword}
        autoComplete="current-password"
      />
      {action.isError ? <ErrorBanner title={action.error.message} /> : null}
      <Button type="submit" variant="primary" disabled={action.isPending}>
        {action.isPending ? 'Signing in…' : 'Sign in'}
      </Button>
    </form>
  )
}
