import { useId, useState } from 'react'

import { cx } from '@/lib/cx'

import styles from './ClampedText.module.css'

/** Beyond this a text is folded to a few lines. Requirement rows run from a few words to a page. */
const LONG_TEXT = 320

/**
 * A requirement's text. A long one is folded so the cards stay comparable, with a button to read
 * it all. The whole text is always in the page: folding only limits what is drawn.
 */
export function ClampedText({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const long = text.length > LONG_TEXT

  return (
    <>
      <p id={id} className={cx(styles.text, long && !open && styles.folded)}>
        {text}
      </p>
      {long ? (
        <button
          type="button"
          className={styles.toggle}
          aria-expanded={open}
          aria-controls={id}
          onClick={() => setOpen((value) => !value)}
        >
          {open ? 'Show less' : 'Show more'}
        </button>
      ) : null}
    </>
  )
}
