import { useCallback, useEffect, useRef, useState } from 'react'

import { previewKind } from './previewKind'

/** The file being previewed, and for a PDF the address the browser's own viewer opens it from. */
export interface PreviewSource {
  file: File
  url: string | null
}

/**
 * Holds the chosen file for the preview. The address for a PDF is made when the file is chosen,
 * and given back to the browser when the file changes or the page goes away, so a big PDF does
 * not stay in memory after it has been replaced.
 */
export function usePreviewSource() {
  const [source, setSource] = useState<PreviewSource | null>(null)
  const current = useRef<string | null>(null)

  const choose = useCallback((file: File | null) => {
    if (current.current) URL.revokeObjectURL(current.current)
    // The type is set here, not trusted from the file: some systems report none for a dropped
    // file, and the browser would then show the PDF's bytes as text instead of opening a viewer.
    current.current =
      file && previewKind(file.name) === 'pdf'
        ? URL.createObjectURL(new Blob([file], { type: 'application/pdf' }))
        : null
    setSource(file ? { file, url: current.current } : null)
  }, [])

  useEffect(
    () => () => {
      if (current.current) URL.revokeObjectURL(current.current)
    },
    [],
  )

  return { source, choose }
}
