import type { ReactNode } from 'react'
import { Outlet, useLocation } from 'react-router-dom'

import { BackButton } from './BackButton'
import { Header } from './Header'
import styles from './AppShell.module.css'

/** Where Back goes for a page opened directly: a document belongs to the list, the rest to the start. */
function backFallback(pathname: string): string {
  return pathname.startsWith('/documents/') ? '/documents' : '/'
}

/** The frame around every page: skip link, header, a Back button, and the page itself. */
export function AppShell({ account }: { account?: ReactNode }) {
  const { pathname } = useLocation()
  // The upload page is where everything starts: there is nothing to go back to.
  const showBack = pathname !== '/'

  return (
    <div className={styles.shell}>
      <a href="#main" className={styles.skip}>
        Skip to content
      </a>
      <Header account={account} />
      <main id="main" className={styles.main}>
        {showBack ? (
          <div className={styles.back}>
            <BackButton fallback={backFallback(pathname)} />
          </div>
        ) : null}
        <Outlet />
      </main>
    </div>
  )
}
