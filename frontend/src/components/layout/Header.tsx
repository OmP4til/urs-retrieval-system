import { NavLink } from 'react-router-dom'

import { cx } from '@/lib/cx'

import { HealthIndicator } from './HealthIndicator'
import styles from './Header.module.css'

const LINKS = [
  { to: '/', label: 'Upload', end: true },
  { to: '/documents', label: 'Documents', end: false },
  { to: '/activity', label: 'Recent activity', end: false },
] as const

export function Header() {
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
              {link.label}
            </NavLink>
          ))}
        </nav>

        <HealthIndicator />
      </div>
    </header>
  )
}
