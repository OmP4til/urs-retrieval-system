import { useEffect, useRef, useState } from 'react'

import { Button, Notice, Spinner } from '@/components/ui'

import { fitScale, lengthToPixels } from './fitScale'
import styles from './FilePreview.module.css'
import { lockDownLinks } from './lockDownLinks'

/**
 * A Word file drawn as pages by docx-preview, in the browser; nothing is sent anywhere. The
 * library is loaded only when somebody chooses a Word file, so the upload page stays light.
 */
export function DocxView({ file }: { file: File }) {
  const host = useRef<HTMLDivElement>(null)
  const region = useRef<HTMLDivElement>(null)
  const [outcome, setOutcome] = useState<{ file: File; failed: boolean } | null>(null)
  const [fitWidth, setFitWidth] = useState(true)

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
          // A Word file can carry a whole web page inside it, which the library would draw in a
          // frame. The file came from somebody else, so that part is left out.
          renderAltChunks: false,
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

  // Pages come out at their real size, and a landscape page is wider than the panel. Scale them to
  // the panel's width, and again whenever the panel changes size. The scale goes to the CSS as a
  // variable; the page itself is not touched.
  useEffect(() => {
    const box = region.current
    const element = host.current
    if (!box || !element || status !== 'ready') return

    function apply() {
      if (!box || !element) return
      const page = element.querySelector<HTMLElement>('section')
      const wrapper = element.querySelector<HTMLElement>('div')
      const pageWidth = lengthToPixels(page?.style.width)
      const padding = wrapper ? getComputedStyle(wrapper) : null
      const sides = padding
        ? lengthToPixels(padding.paddingLeft) + lengthToPixels(padding.paddingRight)
        : 0
      const scale = fitWidth ? fitScale(pageWidth, sides, box.clientWidth) : 1
      box.style.setProperty('--page-scale', String(scale))
    }

    apply()
    if (typeof ResizeObserver === 'undefined') return
    const watcher = new ResizeObserver(apply)
    watcher.observe(box)
    return () => watcher.disconnect()
  }, [status, fitWidth])

  return (
    <>
      {status === 'loading' ? <Spinner label="Drawing the pages" /> : null}
      {status === 'failed' ? (
        <Notice tone="warning">
          This file could not be drawn here. It may still upload and process normally.
        </Notice>
      ) : null}
      {status === 'ready' ? (
        <div className={styles.tools}>
          <Button onClick={() => setFitWidth((current) => !current)} aria-pressed={!fitWidth}>
            {fitWidth ? 'Show at actual size' : 'Fit to width'}
          </Button>
        </div>
      ) : null}
      {/* A scrolling region must be focusable, or keyboard users cannot scroll it. */}
      <div
        ref={region}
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
