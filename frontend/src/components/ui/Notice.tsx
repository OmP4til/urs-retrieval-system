import type { ReactNode } from 'react'

import { cx } from '@/lib/cx'

import styles from './Notice.module.css'

type Tone = 'info' | 'success' | 'warning'

/** A calm, non-error message: "already stored", "saved in this browser only". */
export function Notice({ tone = 'info', children }: { tone?: Tone; children: ReactNode }) {
  return (
    <div className={cx(styles.notice, styles[tone])} role="status">
      {children}
    </div>
  )
}
