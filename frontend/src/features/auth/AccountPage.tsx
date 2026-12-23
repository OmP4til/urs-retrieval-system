import { Card, PageHeader } from '@/components/ui'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'
import { useSession } from '@/hooks/useSession'

import styles from './AccountPage.module.css'
import { ChangePasswordForm } from './ChangePasswordForm'

export function AccountPage() {
  useDocumentTitle('Your account')
  const user = useSession().data?.user

  return (
    <div className={styles.page}>
      <PageHeader
        title="Your account"
        subtitle={user ? `Signed in as ${user.name} (${user.email}).` : undefined}
      />
      <Card title="Change your password">
        <ChangePasswordForm />
      </Card>
    </div>
  )
}
