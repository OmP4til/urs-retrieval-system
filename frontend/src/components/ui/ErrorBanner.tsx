import type { ReactNode } from 'react'

import styles from './ErrorBanner.module.css'

interface ErrorBannerProps {
  title: string
  children?: ReactNode
  /** A button or link offering a way forward, such as "Try again". */
  action?: ReactNode
}

export function ErrorBanner({ title, children, action }: ErrorBannerProps) {
  return (
    <div className={styles.banner} role="alert">
      <div>
        <strong className={styles.title}>{title}</strong>
        {children ? <div className={styles.body}>{children}</div> : null}
      </div>
      {action ? <div>{action}</div> : null}
    </div>
  )
}
