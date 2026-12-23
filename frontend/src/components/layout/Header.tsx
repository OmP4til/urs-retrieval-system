import type { ReactNode } from 'react'
import { NavLink } from 'react-router-dom'

import { Icon } from '@/components/ui'
import { cx } from '@/lib/cx'

import { HealthIndicator } from './HealthIndicator'
import styles from './Header.module.css'

const LINKS = [
  { to: '/', label: 'Upload', icon: 'upload', end: true },
  { to: '/documents', label: 'Documents', icon: 'documents', end: false },
  { to: '/activity', label: 'Recent activity', icon: 'activity', end: false },
] as const

/** `account` is who is signed in, handed in so the layout need not know about accounts. */
export function Header({ account }: { account?: ReactNode }) {
  return (
    <header className={styles.header}>
      <div className={styles.inner}>
        <NavLink to="/" className={styles.brand} aria-label="URS Response home">
          <img src="/glatt-logo.png" alt="Glatt" className={styles.logo} />
          <span className={styles.name}>URS Response</span>
        </NavLink>

        <nav aria-label="Main" className={styles.nav}>
          {LINKS.map((link) => (
            <NavLink
              key={link.to}
              to={link.to}
              end={link.end}
              className={({ isActive }) => cx(styles.link, isActive && styles.active)}
            >
              <Icon name={link.icon} />
              {link.label}
            </NavLink>
          ))}
        </nav>

        <HealthIndicator />
        {account}
      </div>
    </header>
  )
}
