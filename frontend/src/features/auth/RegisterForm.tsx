import { useState, type FormEvent } from 'react'

import { Button, ErrorBanner, PasswordField, TextField } from '@/components/ui'

import styles from './form.module.css'
import { MIN_PASSWORD_CHARS, PASSWORD_HINT } from './passwordRules'
import { useAuthActions } from './useAuthActions'

export function RegisterForm({ emailDomain }: { emailDomain: string }) {
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const { register: action } = useAuthActions()

  function submit(event: FormEvent) {
    event.preventDefault()
    action.mutate({ name, email, password })
  }

  return (
    <form className={styles.form} onSubmit={submit}>
      <TextField
        label="Full name"
        value={name}
        onValueChange={setName}
        hint="Shown to colleagues beside the responses you save."
        autoComplete="name"
        maxLength={100}
        required
      />
      <TextField
        label="Work email"
        type="email"
        value={email}
        onValueChange={setEmail}
        hint={`Must end in @${emailDomain}.`}
        autoComplete="username"
        required
      />
      <PasswordField
        label="Password"
        value={password}
        onValueChange={setPassword}
        hint={PASSWORD_HINT}
        minLength={MIN_PASSWORD_CHARS}
        autoComplete="new-password"
      />
      {action.isError ? <ErrorBanner title={action.error.message} /> : null}
      <Button type="submit" variant="primary" disabled={action.isPending}>
        {action.isPending ? 'Creating account…' : 'Create account'}
      </Button>
    </form>
  )
}
