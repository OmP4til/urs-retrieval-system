import { useMutation } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'

import { changePassword } from '@/api'
import { Button, ErrorBanner, Notice, PasswordField } from '@/components/ui'

import styles from './form.module.css'
import { MIN_PASSWORD_CHARS, PASSWORD_HINT } from './passwordRules'

export function ChangePasswordForm() {
  const [current, setCurrent] = useState('')
  const [next, setNext] = useState('')
  const action = useMutation({
    mutationFn: () => changePassword(current, next),
    onSuccess: () => {
      setCurrent('')
      setNext('')
    },
  })

  function submit(event: FormEvent) {
    event.preventDefault()
    action.mutate()
  }

  return (
    <form className={styles.form} onSubmit={submit}>
      <PasswordField
        label="Current password"
        value={current}
        onValueChange={setCurrent}
        autoComplete="current-password"
      />
      <PasswordField
        label="New password"
        value={next}
        onValueChange={setNext}
        hint={PASSWORD_HINT}
        minLength={MIN_PASSWORD_CHARS}
        autoComplete="new-password"
      />
      {action.isError ? <ErrorBanner title={action.error.message} /> : null}
      {action.isSuccess ? (
        <Notice tone="success">
          Password changed. You are still signed in here and signed out everywhere else.
        </Notice>
      ) : null}
      <Button type="submit" variant="primary" disabled={action.isPending}>
        {action.isPending ? 'Changing…' : 'Change password'}
      </Button>
    </form>
  )
}
