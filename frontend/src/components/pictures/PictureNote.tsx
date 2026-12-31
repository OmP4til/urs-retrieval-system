import { useId, useState } from 'react'

import { pictureUrl, type PictureRef } from '@/api'

import { OriginalPicture } from './OriginalPicture'
import styles from './PictureNote.module.css'

/** What the reader writes where it saw a sign it did not know, such as "≤". */
const UNKNOWN_SIGN = '[?]'

interface PictureNoteProps {
  picture: PictureRef | null | undefined
  /** The text the picture belongs to. */
  text: string
  /** Names what the picture is for, so several on one page can be told apart. */
  subject: string
}

/**
 * Under a text that came from a picture, or goes with one: a warning to check it, and the original
 * picture to check it against. The picture is only fetched when it is opened.
 */
export function PictureNote({ picture, text, subject }: PictureNoteProps) {
  const [open, setOpen] = useState(false)
  const id = useId()
  if (!picture || picture.keys.length === 0) return null

  const count = picture.keys.length
  const noun = count === 1 ? 'picture' : `${count} pictures`

  return (
    <div className={styles.note}>
      <p className={styles.line}>
        {picture.read ? (
          <span className={styles.check}>
            Read from a picture, please check
            {text.includes(UNKNOWN_SIGN)
              ? `. ${UNKNOWN_SIGN} is a sign that could not be read`
              : ''}
          </span>
        ) : null}
        <button
          type="button"
          className={styles.toggle}
          aria-expanded={open}
          aria-controls={id}
          onClick={() => setOpen((value) => !value)}
        >
          {open ? 'Hide' : 'Show'} {noun} <span className="visually-hidden">for: {subject}</span>
        </button>
      </p>
      <div id={id} className={styles.pictures} hidden={!open}>
        {open
          ? picture.keys.map((key, index) => (
              <OriginalPicture
                key={key}
                url={pictureUrl(picture.document_id, key)}
                alt={`Original picture${count > 1 ? ` ${index + 1} of ${count}` : ''} for: ${subject}`}
              />
            ))
          : null}
      </div>
    </div>
  )
}
