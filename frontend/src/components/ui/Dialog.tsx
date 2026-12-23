import { useEffect, useId, useRef, type ReactNode } from 'react'

import styles from './Dialog.module.css'

/**
 * A box over the page that has to be dealt with before going on: it cannot be dismissed with
 * Escape. The page behind it stays as it was.
 */
export function Dialog({ title, children }: { title: string; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  const titleId = useId()

  useEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    const keepOpen = () => {
      if (dialog.isConnected && !dialog.open) dialog.showModal()
    }
    const ignore = (event: Event) => event.preventDefault()
    keepOpen()
    dialog.addEventListener('cancel', ignore)
    dialog.addEventListener('close', keepOpen) // browsers close on a second Escape regardless
    return () => {
      dialog.removeEventListener('cancel', ignore)
      dialog.removeEventListener('close', keepOpen)
      dialog.close()
    }
  }, [])

  return (
    <dialog ref={ref} className={styles.dialog} aria-labelledby={titleId}>
      <h2 id={titleId}>{title}</h2>
      {children}
    </dialog>
  )
}
