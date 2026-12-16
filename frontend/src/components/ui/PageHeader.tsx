import type { ReactNode } from 'react'

import styles from './PageHeader.module.css'

interface PageHeaderProps {
  title: string
  /** One or two sentences saying what the page is for. */
  subtitle?: ReactNode
  /** Sits beside the title: a status, a link. */
  children?: ReactNode
}

/** The top of a page: its one h1, what it is for, and anything that belongs beside them. */
export function PageHeader({ title, subtitle, children }: PageHeaderProps) {
  return (
    <header className={styles.header}>
      <div className={styles.row}>
        <h1>{title}</h1>
        {children}
      </div>
      {subtitle ? <p className={styles.subtitle}>{subtitle}</p> : null}
    </header>
  )
}
