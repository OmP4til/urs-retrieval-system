import { useState } from 'react'
import { Link } from 'react-router-dom'

import type { DocumentSummary } from '@/api'
import { Button } from '@/components/ui'

import styles from './DocumentsPage.module.css'
import { ProfileEditor } from './ProfileEditor'

/** One stored document, with its details editable in place. */
export function DocumentRow({ document }: { document: DocumentSummary }) {
  const [editing, setEditing] = useState(false)
  const machineTypes = document.machine_types ?? []

  return (
    <>
      <tr>
        <td>
          <Link to={`/documents/${document.id}`}>{document.name}</Link>
        </td>
        <td>{document.customer ?? <span className={styles.unset}>Not set</span>}</td>
        <td>
          {machineTypes.length > 0 ? (
            machineTypes.join(', ')
          ) : (
            <span className={styles.unset}>Not set</span>
          )}
        </td>
        <td className={styles.number}>{document.requirement_count.toLocaleString('en-US')}</td>
        <td className={styles.number}>
          <Button
            variant="ghost"
            aria-expanded={editing}
            aria-label={`Edit details of ${document.name}`}
            onClick={() => setEditing((open) => !open)}
          >
            Edit
          </Button>
        </td>
      </tr>
      {editing ? (
        <tr>
          <td colSpan={5}>
            <ProfileEditor document={document} onClose={() => setEditing(false)} />
          </td>
        </tr>
      ) : null}
    </>
  )
}
