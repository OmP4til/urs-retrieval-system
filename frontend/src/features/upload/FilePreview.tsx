import { EmptyState, Notice } from '@/components/ui'

import { DocxView } from './DocxView'
import styles from './FilePreview.module.css'
import { MAX_DOCX_PREVIEW_BYTES, previewKind } from './previewKind'
import type { PreviewSource } from './usePreviewSource'
import { formatBytes } from './validation'

/**
 * The right-hand side of the upload page: the chosen file, drawn so a reviewer can scroll through
 * it and see it is the right one before it is uploaded. A PDF opens in the browser's own viewer; a
 * Word file is drawn page by page.
 */
export function FilePreview({ source }: { source: PreviewSource | null }) {
  if (!source) {
    return (
      <div className={styles.panel}>
        <EmptyState title="Nothing to preview yet">
          Choose a document and its pages appear here, so you can check it before uploading.
        </EmptyState>
      </div>
    )
  }

  const { file, url } = source
  const kind = previewKind(file.name)

  return (
    <div className={styles.panel}>
      <div className={styles.head}>
        <strong className={styles.name}>{file.name}</strong>
        <span className={styles.meta}>{formatBytes(file.size)}</span>
      </div>

      {kind === 'pdf' && url ? (
        <iframe
          className={styles.frame}
          src={`${url}#view=FitH`}
          title={`Preview of ${file.name}`}
        />
      ) : null}

      {kind === 'docx' && file.size <= MAX_DOCX_PREVIEW_BYTES ? <DocxView file={file} /> : null}

      {kind === 'docx' && file.size > MAX_DOCX_PREVIEW_BYTES ? (
        <Notice>
          This file is too large to draw in the browser ({formatBytes(file.size)}). It can still be
          uploaded.
        </Notice>
      ) : null}

      {kind === 'doc' ? (
        <Notice>
          Old .doc files cannot be previewed here. It can still be uploaded; save it as .docx first
          if you want to look at it.
        </Notice>
      ) : null}
    </div>
  )
}
