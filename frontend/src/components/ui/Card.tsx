import type { ReactNode } from 'react'

import { cx } from '@/lib/cx'

import styles from './Card.module.css'

interface CardProps {
  title?: string
  children: ReactNode
  className?: string
}

/** A bordered panel. With a title it is a labelled region screen readers can jump to. */
export function Card({ title, children, className }: CardProps) {
  return (
    <section className={cx(styles.card, className)} aria-label={title}>
      {title ? <h2 className={styles.title}>{title}</h2> : null}
      {children}
    </section>
  )
}
