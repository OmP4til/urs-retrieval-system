import { useId, useState, type DragEvent } from 'react'

import { Icon } from '@/components/ui'
import { cx } from '@/lib/cx'

import styles from './FileDropzone.module.css'
import { ACCEPTED_EXTENSIONS, formatBytes } from './validation'

interface FileDropzoneProps {
  file: File | null
  onFile: (file: File | null) => void
  disabled?: boolean
}

/**
 * Pick a file by clicking or dragging one in. The real control is a visually hidden
 * file input inside a label, so keyboard and screen-reader users get a normal
 * file picker.
 */
export function FileDropzone({ file, onFile, disabled = false }: FileDropzoneProps) {
  const inputId = useId()
  const [dragging, setDragging] = useState(false)

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    setDragging(false)
    if (disabled) return
    onFile(event.dataTransfer.files[0] ?? null)
  }

  return (
    <label
      htmlFor={inputId}
      className={cx(styles.zone, dragging && styles.dragging, disabled && styles.disabled)}
      onDragOver={(event) => {
        event.preventDefault()
        if (!disabled) setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <input
        id={inputId}
        type="file"
        className="visually-hidden"
        accept={ACCEPTED_EXTENSIONS.join(',')}
        disabled={disabled}
        onChange={(event) => onFile(event.target.files?.[0] ?? null)}
      />
      <span className={styles.badge}>
        <Icon name={file ? 'documents' : 'upload'} size={26} />
      </span>
      {file ? (
        <span className={styles.chosen}>
          <strong className={styles.fileName}>{file.name}</strong>
          <span className={styles.meta}>
            {formatBytes(file.size)} · click to choose a different file
          </span>
        </span>
      ) : (
        <span className={styles.prompt}>
          <strong>Drag a document here, or click to choose one</strong>
          <span className={styles.meta}>{ACCEPTED_EXTENSIONS.join(', ')} · up to 200 MB</span>
        </span>
      )}
    </label>
  )
}
