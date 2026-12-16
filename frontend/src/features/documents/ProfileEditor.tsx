import { useState, type FormEvent } from 'react'

import type { DocumentSummary } from '@/api'
import { ProfileFields } from '@/components/profile/ProfileFields'
import { Button, ErrorBanner } from '@/components/ui'
import { useProfileOptions } from '@/hooks/useProfileOptions'

import styles from './DocumentsPage.module.css'
import { useSaveProfile } from './useSaveProfile'

interface ProfileEditorProps {
  document: DocumentSummary
  onClose: () => void
}

/** Set or correct who a stored document is from and what machines it is about. */
export function ProfileEditor({ document, onClose }: ProfileEditorProps) {
  const options = useProfileOptions()
  const save = useSaveProfile()
  const [customer, setCustomer] = useState(document.customer ?? '')
  const [machineTypes, setMachineTypes] = useState<string[]>(document.machine_types ?? [])

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    save.mutate(
      {
        documentId: document.id,
        customer: customer.trim() || null,
        // A type that has since left the list cannot be saved again.
        machine_types: machineTypes.filter((type) => options.data?.machine_types.includes(type)),
      },
      { onSuccess: onClose },
    )
  }

  return (
    <form
      className={styles.editor}
      aria-label={`Details of ${document.name}`}
      onSubmit={handleSubmit}
    >
      <ProfileFields
        customer={customer}
        machineTypes={machineTypes}
        options={options.data}
        onCustomerChange={setCustomer}
        onMachineTypesChange={setMachineTypes}
        disabled={save.isPending}
      />
      {save.isError ? (
        <ErrorBanner title="The details were not saved">{save.error.message}</ErrorBanner>
      ) : null}
      <div className={styles.editorActions}>
        <Button type="submit" variant="primary" disabled={save.isPending || !options.data}>
          {save.isPending ? 'Saving…' : 'Save'}
        </Button>
        <Button variant="ghost" onClick={onClose} disabled={save.isPending}>
          Cancel
        </Button>
      </div>
    </form>
  )
}
