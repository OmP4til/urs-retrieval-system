import { useId, useRef, type KeyboardEvent } from 'react'

import { Button, Icon, type IconName } from '@/components/ui'
import { cx } from '@/lib/cx'
import { pluralize } from '@/lib/format'

import styles from './ResultFinder.module.css'
import { TABLE_ORDER, TABLES, tableAnchor, tabId, type TableId } from './tableSpecs'

interface ResultFinderProps {
  query: string
  onQueryChange: (query: string) => void
  /** How many rows each list shows now, and how many it holds. */
  shown: Record<TableId, number>
  totals: Record<TableId, number>
  active: TableId
  onSelect: (id: TableId) => void
}

const ICONS: Record<TableId, IconName> = {
  deviation: 'alert',
  historical: 'check',
  no_match: 'pencil',
}

/** The tab an arrow, Home or End key leads to from `current`, or undefined for any other key. */
function tabForKey(key: string, current: TableId): TableId | undefined {
  const at = TABLE_ORDER.indexOf(current)
  const last = TABLE_ORDER.length - 1
  if (key === 'ArrowRight') return TABLE_ORDER[at === last ? 0 : at + 1]
  if (key === 'ArrowLeft') return TABLE_ORDER[at === 0 ? last : at - 1]
  if (key === 'Home') return TABLE_ORDER[0]
  if (key === 'End') return TABLE_ORDER[last]
  return undefined
}

/**
 * A bar that stays at the top while a reviewer works down a long result: a tab for each of the
 * three lists, and a search box that filters all of them at once.
 */
export function ResultFinder({
  query,
  onQueryChange,
  shown,
  totals,
  active,
  onSelect,
}: ResultFinderProps) {
  const inputId = useId()
  const inputRef = useRef<HTMLInputElement>(null)
  const searching = query.trim() !== ''
  const totalAll = TABLE_ORDER.reduce((sum, id) => sum + totals[id], 0)
  const shownAll = TABLE_ORDER.reduce((sum, id) => sum + shown[id], 0)

  // Arrow keys move between tabs and Tab leaves them, as a tab list is expected to behave.
  const onKey = (event: KeyboardEvent<HTMLButtonElement>) => {
    const next = tabForKey(event.key, active)
    if (next === undefined) return
    event.preventDefault()
    onSelect(next)
    document.getElementById(tabId(next))?.focus()
  }

  return (
    <div className={styles.finder}>
      <div className={styles.tabs} role="tablist" aria-label="Result lists">
        {TABLE_ORDER.map((id) => {
          const spec = TABLES[id]
          return (
            <button
              key={id}
              id={tabId(id)}
              type="button"
              role="tab"
              aria-selected={id === active}
              aria-controls={tableAnchor(id)}
              tabIndex={id === active ? 0 : -1}
              className={cx(styles.tab, styles[spec.accent])}
              onClick={() => onSelect(id)}
              onKeyDown={onKey}
            >
              <Icon name={ICONS[id]} />
              <span>{spec.title}</span>
              <span className={styles.count}>
                {searching ? `${shown[id].toLocaleString('en-US')} of ` : ''}
                {totals[id].toLocaleString('en-US')}
              </span>
            </button>
          )
        })}
      </div>

      <div className={styles.search} role="search">
        <label htmlFor={inputId} className="visually-hidden">
          Search all three tables
        </label>
        <span className={styles.glass}>
          <Icon name="search" />
        </span>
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
