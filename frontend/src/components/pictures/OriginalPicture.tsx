import { useState } from 'react'

import styles from './PictureNote.module.css'

/** One picture from the Word file. It opens full size in a new tab. */
export function OriginalPicture({ url, alt }: { url: string; alt: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) {
    return (
      <p className={styles.missing} role="status">
        This picture cannot be shown. Look for it in the original Word file.
      </p>
    )
  }
  return (
    <a href={url} target="_blank" rel="noreferrer" title="Open full size">
      <img className={styles.picture} src={url} alt={alt} onError={() => setFailed(true)} />
    </a>
  )
}
