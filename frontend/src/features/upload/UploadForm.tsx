import { useRef, useState, type FormEvent } from 'react'
import { flushSync } from 'react-dom'

import type { Mode, ProfileOptions } from '@/api'
import { ProfileFields } from '@/components/profile/ProfileFields'
import { Button, ErrorBanner } from '@/components/ui'

import { FileDropzone } from './FileDropzone'
import { MODE_OPTIONS } from './modes'
import styles from './UploadForm.module.css'
import { validateFile } from './validation'

export interface UploadSubmission {
  file: File
  mode: Mode
  force: boolean
  /** Empty when only the comments are being read, which stores nothing. */
  customer: string
  machineTypes: string[]
}

interface UploadFormProps {
  onSubmit: (submission: UploadSubmission) => void
  isSubmitting: boolean
  /** A problem reported by the server for the last attempt. */
  serverError?: string | null
  /** Told whenever the chosen file changes (or is cleared), so a preview can follow it. */
  onFileChange?: (file: File | null) => void
  /** The customers on file and the machine types; undefined until the server has said. */
  options?: ProfileOptions
  /** Reads the customer's name from a file, or null when it does not say. */
  findCustomer?: (file: File) => Promise<string | null>
}

export function UploadForm({
  onSubmit,
  isSubmitting,
  serverError = null,
  onFileChange,
  options,
  findCustomer,
}: UploadFormProps) {
  const [file, setFile] = useState<File | null>(null)
  const [mode, setMode] = useState<Mode>('match')
  const [force, setForce] = useState(false)
  const [customer, setCustomer] = useState('')
  // The name that was read from the file, while it stands as it was read.
  const [readName, setReadName] = useState<string | null>(null)
  const latestFile = useRef<File | null>(null)
  const customerInput = useRef('')
  const [machineTypes, setMachineTypes] = useState<string[]>([])
  // Changing this starts the file picker afresh. A picker that has already held a file will not
  // report the very same file chosen again, which is exactly what someone who removed a wrong
  // file and then changes their mind would do.
  const [pickerKey, setPickerKey] = useState(0)
  const form = useRef<HTMLFormElement>(null)

  function chooseFile(next: File | null) {
    setFile(next)
    onFileChange?.(next)
    latestFile.current = next
    // A name read from the previous file does not belong to this one. A typed name stays.
    if (readName !== null) changeCustomer('')
    if (next && findCustomer && validateFile(next) === null) void fillInCustomer(next, findCustomer)
  }

  async function fillInCustomer(from: File, find: (file: File) => Promise<string | null>) {
    // Only a convenience: if the name cannot be read, it is typed as before.
    const name = await find(from).catch(() => null)
    if (name === null || latestFile.current !== from) return
    // Someone who has started typing knows better than the file.
    if (customerInput.current !== '') return
    changeCustomer(name)
    setReadName(name)
  }

  function changeCustomer(value: string) {
    customerInput.current = value
    setCustomer(value)
    setReadName(null)
  }

  function removeFile() {
    flushSync(() => {
      chooseFile(null)
      setPickerKey((key) => key + 1)
    })
    // The button that was just pressed has gone; put the keyboard back on the picker instead of
    // dropping it at the top of the page.
    form.current?.querySelector<HTMLInputElement>('input[type=file]')?.focus()
  }

  // Derived from the file, not stored: it can never disagree with it.
  const fileProblem = file ? validateFile(file) : null
  // Only a mode that stores the document needs to know whose it is.
  const describes = mode !== 'comments'
  const needsMachine = (options?.machine_types.length ?? 0) > 0
  let missing: string | null = null
  if (describes && customer.trim() === '') missing = 'Enter the customer name to upload.'
  else if (describes && needsMachine && machineTypes.length === 0)
    missing = 'Choose at least one machine type to upload.'
  const canSubmit = file !== null && fileProblem === null && missing === null && !isSubmitting

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || !canSubmit) return
    onSubmit({
      file,
      mode,
      force,
      customer: describes ? customer.trim() : '',
      machineTypes: describes ? machineTypes : [],
    })
  }

  return (
    <form ref={form} className={styles.form} onSubmit={handleSubmit} noValidate>
      <div className={styles.picker}>
        <FileDropzone key={pickerKey} file={file} onFile={chooseFile} disabled={isSubmitting} />
        {file ? (
          <div className={styles.remove}>
            <Button variant="ghost" onClick={removeFile} disabled={isSubmitting}>
              Remove file
            </Button>
          </div>
        ) : null}
      </div>
      {fileProblem ? (
        <ErrorBanner title="This file cannot be uploaded">{fileProblem}</ErrorBanner>
      ) : null}

      {describes ? (
        <ProfileFields
          customer={customer}
          machineTypes={machineTypes}
          options={options}
          onCustomerChange={changeCustomer}
          readFromFile={readName !== null}
          onMachineTypesChange={setMachineTypes}
          disabled={isSubmitting}
        />
      ) : null}

      <fieldset className={styles.modes} disabled={isSubmitting}>
        <legend className={styles.legend}>What should happen to it?</legend>
        {MODE_OPTIONS.map((option) => (
          <label key={option.value} className={styles.mode}>
            <input
              type="radio"
              name="mode"
              value={option.value}
              checked={mode === option.value}
              onChange={() => setMode(option.value)}
            />
            <span>
              <strong>{option.label}</strong>
              <span className={styles.description}>{option.description}</span>
            </span>
          </label>
        ))}
      </fieldset>

      <label className={styles.force}>
        <input
          type="checkbox"
          checked={force}
          disabled={isSubmitting}
          onChange={(event) => setForce(event.target.checked)}
        />
        <span>
          <strong>Force reprocess</strong>
          <span className={styles.description}>
            Read the file again even if a document with this name is already stored.
          </span>
        </span>
      </label>

      {serverError ? (
        <ErrorBanner title="The upload was not accepted">{serverError}</ErrorBanner>
      ) : null}

      <div>
        <Button type="submit" variant="primary" disabled={!canSubmit}>
          {isSubmitting ? 'Uploading…' : 'Upload and process'}
        </Button>
        {file && missing ? <p className={styles.description}>{missing}</p> : null}
      </div>
    </form>
  )
}
