import { useState, type FormEvent } from 'react'

import type { SignedInUser } from '@/api'
import { Button, Dialog, ErrorBanner, PasswordField } from '@/components/ui'
import { startAgain } from '@/lib/page'

import styles from './form.module.css'
import { useAuthActions } from './useAuthActions'

/** Sign in again without losing the page. Only for the same person: the page holds their work. */
export function SessionEndedDialog({ user }: { user: SignedInUser }) {
  const [password, setPassword] = useState('')
  const { signIn: action } = useAuthActions()

  function submit(event: FormEvent) {
    event.preventDefault()
    action.mutate({ email: user.email, password })
  }

  return (
    <Dialog title="Sign in again to carry on">
      <p>
        You have been signed out. The page behind this box is as you left it, including anything you
        were typing.
      </p>
      <form className={styles.form} onSubmit={submit}>
        {/* Tells a password manager whose password to fill in. */}
        <input type="hidden" name="username" autoComplete="username" value={user.email} />
        <PasswordField
          label={`Password for ${user.email}`}
          value={password}
          onValueChange={setPassword}
          autoComplete="current-password"
        />
        {action.isError ? <ErrorBanner title={action.error.message} /> : null}
        <Button type="submit" variant="primary" disabled={action.isPending}>
          {action.isPending ? 'Signing in…' : 'Sign in'}
        </Button>
        <Button variant="ghost" onClick={startAgain}>
          Not {user.name}? Start again
        </Button>
      </form>
    </Dialog>
  )
}
