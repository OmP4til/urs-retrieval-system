import { Button, Icon } from '@/components/ui'

import styles from './Pagination.module.css'

interface PaginationProps {
  /** Zero-based. */
  page: number
  pageSize: number
  total: number
  /** Names the list, so two sets of page buttons are told apart. */
  label: string
  onPage: (page: number) => void
}

/** Which part of a long list is showing, and the way to the rest. Nothing when it fits one page. */
export function Pagination({ page, pageSize, total, label, onPage }: PaginationProps) {
  const pages = Math.ceil(total / pageSize)
  if (pages <= 1) return null
  const first = page * pageSize + 1
  const last = Math.min(total, first + pageSize - 1)
  return (
    <nav className={styles.bar} aria-label={`Pages of ${label}`}>
      <Button disabled={page === 0} onClick={() => onPage(page - 1)}>
        <Icon name="chevronLeft" />
        Previous
      </Button>
      <p className={styles.where}>
        {first.toLocaleString('en-US')}–{last.toLocaleString('en-US')} of{' '}
        {total.toLocaleString('en-US')} · page {page + 1} of {pages}
      </p>
      <Button disabled={page >= pages - 1} onClick={() => onPage(page + 1)}>
        Next
        <Icon name="chevronRight" />
      </Button>
    </nav>
  )
}
