import { useEffect } from 'react'

const APP_NAME = 'URS Response'

/**
 * Set the browser tab title for the page being shown.
 *
 * `null` means "leave the title alone": a view embedded inside another page passes it,
 * so it cannot overwrite the title of the page that contains it.
 */
export function useDocumentTitle(title?: string | null): void {
  useEffect(() => {
    if (title === null) return
    document.title = title ? `${title} · ${APP_NAME}` : APP_NAME
  }, [title])
}
