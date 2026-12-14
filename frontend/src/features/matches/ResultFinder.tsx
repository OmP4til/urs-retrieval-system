import { useId, useRef } from 'react'

import { Button } from '@/components/ui'
import { cx } from '@/lib/cx'
import { pluralize } from '@/lib/format'

import styles from './ResultFinder.module.css'
import { TABLE_ORDER, TABLES, tableAnchor, type TableId } from './tableSpecs'

interface ResultFinderProps {
  query: string
  onQueryChange: (query: string) => void
  /** How many rows each table shows now, and how many it holds. */
  shown: Record<TableId, number>
  totals: Record<TableId, number>
}

function jumpTo(id: TableId) {
  const section = document.getElementById(tableAnchor(id))
  if (!section) return
  section.scrollIntoView({ block: 'start' })
  // Move focus too, so the next Tab starts inside the table a keyboard user asked for.
  section.focus({ preventScroll: true })
}

/**
 * A bar that stays at the top while a reviewer works down a long result: a search box that
 * filters all three tables at once, and a button for each table that scrolls to it.
 */
export function ResultFinder({ query, onQueryChange, shown, totals }: ResultFinderProps) {
  const inputId = useId()
  const inputRef = useRef<HTMLInputElement>(null)
  const searching = query.trim() !== ''
  const totalAll = TABLE_ORDER.reduce((sum, id) => sum + totals[id], 0)
  const shownAll = TABLE_ORDER.reduce((sum, id) => sum + shown[id], 0)

  return (
    <div className={styles.finder}>
      <div className={styles.search} role="search">
        <label htmlFor={inputId} className="visually-hidden">
          Search all three tables
        </label>
        <input
          id={inputId}
          ref={inputRef}
          className={styles.input}
          type="search"
          autoComplete="off"
          placeholder="Search requirements, matches and responses"
          value={query}
          onChange={(event) => onQueryChange(event.target.value)}
        />
        {searching ? (
          <Button
            variant="ghost"
            onClick={() => {
              onQueryChange('')
              // The button disappears with the search; focus goes to the box, not the page top.
              inputRef.current?.focus()
            }}
          >
            Clear search
          </Button>
        ) : null}
      </div>

      <nav className={styles.jump} aria-label="Jump to a table">
        {TABLE_ORDER.map((id) => {
          const spec = TABLES[id]
          return (
            <button
              key={id}
              type="button"
              className={cx(styles.link, styles[spec.accent])}
              onClick={() => jumpTo(id)}
            >
              <span className={styles.name}>{spec.title}</span>
              <span className={styles.count}>
                {searching ? `${shown[id].toLocaleString('en-US')} of ` : ''}
                {totals[id].toLocaleString('en-US')}
              </span>
            </button>
          )
        })}
      </nav>

      {/* Announced as the search changes; empty while nobody is searching. */}
      <p className={styles.summary} role="status">
        {searching
          ? shownAll === 0
            ? 'No requirement matches that search.'
            : `Showing ${shownAll.toLocaleString('en-US')} of ${pluralize(totalAll, 'requirement')}.`
          : ''}
      </p>
    </div>
  )
}
