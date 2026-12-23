import { useState } from 'react'

import { Button } from '@/components/ui'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'

import { RegisterForm } from './RegisterForm'
import { SignInForm } from './SignInForm'
import styles from './SignInPage.module.css'

/** The first page for anyone not signed in: sign in, or create an account. */
export function SignInPage({ emailDomain }: { emailDomain: string }) {
  const [creating, setCreating] = useState(false)
  useDocumentTitle(creating ? 'Create account' : 'Sign in')

  return (
    <main className={styles.page}>
      <div className={styles.panel}>
        <div className={styles.brand}>
          <img src="/glatt-logo.png" alt="Glatt" className={styles.logo} />
          <span className={styles.name}>URS Response</span>
        </div>

        <h1>{creating ? 'Create your account' : 'Sign in'}</h1>
        {creating ? (
          <RegisterForm emailDomain={emailDomain} />
        ) : (
          <SignInForm emailDomain={emailDomain} />
        )}

        <p className={styles.other}>
          {creating ? 'Already have an account?' : 'First time here?'}{' '}
          <Button variant="ghost" onClick={() => setCreating((now) => !now)}>
            {creating ? 'Sign in' : 'Create an account'}
          </Button>
        </p>
        {creating ? null : (
          <p className={styles.help}>
            Forgotten your password? Ask the person who looks after this app for a new one.
          </p>
        )}
      </div>
    </main>
  )
}
