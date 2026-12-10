import { Outlet } from 'react-router-dom'

import { Header } from './Header'
import styles from './AppShell.module.css'

/** The frame around every page: skip link, header, and the page itself. */
export function AppShell() {
  return (
    <div className={styles.shell}>
      <a href="#main" className={styles.skip}>
        Skip to content
      </a>
      <Header />
      <main id="main" className={styles.main}>
        <Outlet />
      </main>
    </div>
  )
}
