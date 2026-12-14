import { useEffect, useRef, useState } from 'react'

import { Notice, Spinner } from '@/components/ui'

import styles from './FilePreview.module.css'
import { lockDownLinks } from './lockDownLinks'

/**
 * A Word file drawn as pages by docx-preview, in the browser; nothing is sent anywhere. The
 * library is loaded only when somebody chooses a Word file, so the upload page stays light.
 */
export function DocxView({ file }: { file: File }) {
  const host = useRef<HTMLDivElement>(null)
  const [outcome, setOutcome] = useState<{ file: File; failed: boolean } | null>(null)

  useEffect(() => {
    const element = host.current
    if (!element) return
    let cancelled = false

    void (async () => {
      try {
        const { renderAsync } = await import('docx-preview')
        if (cancelled) return
        await renderAsync(file, element, element, {
          // Pictures inside the file become data: addresses, which the page's security rules allow.
          useBase64URL: true,
          ignoreLastRenderedPageBreak: true,
        })
        if (cancelled) return
        lockDownLinks(element)
        setOutcome({ file, failed: false })
      } catch {
        if (!cancelled) setOutcome({ file, failed: true })
      }
    })()

    return () => {
      cancelled = true
      element.replaceChildren()
    }
  }, [file])

  const status = outcome?.file !== file ? 'loading' : outcome.failed ? 'failed' : 'ready'

  return (
    <>
      {status === 'loading' ? <Spinner label="Drawing the pages" /> : null}
      {status === 'failed' ? (
        <Notice tone="warning">
          This file could not be drawn here. It may still upload and process normally.
        </Notice>
      ) : null}
      {/* A scrolling region must be focusable, or keyboard users cannot scroll it. */}
      <div
        className={styles.pages}
        role="region"
        aria-label="Pages of the chosen document"
        tabIndex={0}
        hidden={status !== 'ready'}
      >
        <div ref={host} />
      </div>
    </>
  )
}
