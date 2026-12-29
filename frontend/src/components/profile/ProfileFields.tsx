import { useId } from 'react'

import type { ProfileOptions } from '@/api'
import { customerKey } from '@/lib/customerKey'

import styles from './ProfileFields.module.css'

interface ProfileFieldsProps {
  customer: string
  machineTypes: readonly string[]
  /** What the server offers; undefined while it loads or if it could not be read. */
  options: ProfileOptions | undefined
  onCustomerChange: (value: string) => void
  onMachineTypesChange: (values: string[]) => void
  disabled?: boolean
  /** The customer's name was read from the document and nobody has changed it. */
  readFromFile?: boolean
}

/**
 * Who a URS is from and what machines it asks for. The customer box suggests the names on file
 * and takes a new one; any number of machine types can be ticked.
 */
export function ProfileFields({
  customer,
  machineTypes,
  options,
  onCustomerChange,
  onMachineTypesChange,
  disabled = false,
  readFromFile = false,
}: ProfileFieldsProps) {
  const listId = useId()
  const hintId = useId()
  const key = customerKey(customer)
  const known = options?.customers.find((name) => customerKey(name) === key)

  function toggle(value: string, checked: boolean) {
    const chosen = new Set(machineTypes)
    if (checked) chosen.add(value)
    else chosen.delete(value)
    // Kept in the order they are offered, whatever order they were ticked in.
    onMachineTypesChange((options?.machine_types ?? []).filter((type) => chosen.has(type)))
  }

  return (
    <div className={styles.fields}>
      <div>
        <label className={styles.customer}>
          <span className={styles.label}>Customer name</span>
          <input
            type="text"
            list={listId}
            value={customer}
            maxLength={120}
            autoComplete="off"
            disabled={disabled}
            aria-describedby={hintId}
            onChange={(event) => onCustomerChange(event.target.value)}
          />
        </label>
        <datalist id={listId}>
          {options?.customers.map((name) => (
            <option key={name} value={name} />
          ))}
        </datalist>
        <p id={hintId} className={styles.hint} aria-live="polite">
          {readFromFile ? 'Read from the document, please check it. ' : ''}
          {key === ''
            ? 'Start typing to pick a customer already on file, or enter a new one.'
            : known
              ? `${known} is on file. Their earlier documents are looked at first.`
              : 'New customer. It will be added to the list.'}
        </p>
      </div>

      {options ? (
        <fieldset className={styles.machines} disabled={disabled}>
          <legend className={styles.label}>Machine type (choose all that apply)</legend>
          {options.machine_types.length === 0 ? (
            <p className={styles.hint}>No machine types are set up yet.</p>
          ) : (
            <div className={styles.choices}>
              {options.machine_types.map((type) => (
                <label key={type} className={styles.choice}>
                  <input
                    type="checkbox"
                    checked={machineTypes.includes(type)}
                    onChange={(event) => toggle(type, event.target.checked)}
                  />
                  {type}
                </label>
              ))}
            </div>
          )}
        </fieldset>
      ) : null}
    </div>
  )
}
