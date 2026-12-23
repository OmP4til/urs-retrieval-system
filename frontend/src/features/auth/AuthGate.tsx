import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useState, type ReactNode } from 'react'

import { onSignInNeeded, queryKeys, type SignedInUser } from '@/api'
import { Button, ErrorBanner, Spinner } from '@/components/ui'
import { useSession } from '@/hooks/useSession'
import { startAgain } from '@/lib/page'

import styles from './AuthGate.module.css'
import { SessionEndedDialog } from './SessionEndedDialog'
import { SignInPage } from './SignInPage'

/**
 * Shows the app to someone signed in, and the sign-in page to anyone else.
 *
 * If the session ends while the app is open, the page stays as it is, with a sign-in box over it:
 * replacing the page would throw away a response that is still being typed.
 */
export function AuthGate({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient()
  const session = useSession()
  const user = session.data?.user ?? null

  // Whose page this is, from the moment they sign in until it is loaded again.
  const [owner, setOwner] = useState<SignedInUser | null>(null)
  if (user && !owner) setOwner(user)

  // A refused request only means "look again": the session itself says whether it has ended.
  useEffect(
    () => onSignInNeeded(() => void queryClient.invalidateQueries({ queryKey: queryKeys.session })),
    [queryClient],
  )

  // Another tab signed in as someone else. What is on this page must not be saved in their name.
  const replaced = owner !== null && user !== null && user.email !== owner.email
  useEffect(() => {
    if (replaced) startAgain()
  }, [replaced])

  if (owner && !replaced) {
    return (
      <>
        {children}
        {user ? null : <SessionEndedDialog user={owner} />}
      </>
    )
  }
  if (session.data && !replaced) return <SignInPage emailDomain={session.data.email_domain} />
  return (
    <main className={styles.wait}>
      {session.isError ? (
        <ErrorBanner
          title="Could not open the app"
          action={<Button onClick={() => void session.refetch()}>Try again</Button>}
        >
          {session.error.message}
        </ErrorBanner>
      ) : (
        <Spinner label="Opening" />
      )}
    </main>
  )
}
