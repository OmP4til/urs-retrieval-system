import { Link } from 'react-router-dom'

import { Button, Icon } from '@/components/ui'
import { useSession } from '@/hooks/useSession'

import styles from './AccountMenu.module.css'
import { useAuthActions } from './useAuthActions'

/** Who is signed in, and the way out. Sits in the header. */
export function AccountMenu() {
  const user = useSession().data?.user
  const { signOut } = useAuthActions()
  if (!user) return null

  return (
    <div className={styles.menu}>
      <Link to="/account" className={styles.person} title={user.email}>
        <Icon name="person" />
        <span className="visually-hidden">Your account: </span>
        <span className={styles.name}>{user.name}</span>
      </Link>
      <Button variant="ghost" disabled={signOut.isPending} onClick={() => signOut.mutate()}>
        {signOut.isError ? 'Sign out failed, try again' : 'Sign out'}
      </Button>
    </div>
  )
}
