import type { PreferenceInfo } from '@/api'
import { Notice } from '@/components/ui'
import { pluralize } from '@/lib/format'

/** Says whose earlier work was looked at first, so the order of the matches can be trusted. */
export function PreferenceNote({ preference }: { preference: PreferenceInfo }) {
  const { customer, machine_types: machineTypes } = preference
  return (
    <Notice tone="info">
      <p>
        {customer ? (
          preference.customer_documents > 0 ? (
            <>
              <strong>{customer}</strong>:{' '}
              {pluralize(preference.customer_documents, 'earlier document')} from this customer
              looked at first. {pluralize(preference.from_customer, 'requirement')} matched from
              them.
            </>
          ) : (
            <>
              No earlier documents on file for <strong>{customer}</strong>, so matches come from
              other sources.
            </>
          )
        ) : null}
        {machineTypes.length > 0 ? ` Machine type: ${machineTypes.join(', ')}.` : null}
      </p>
    </Notice>
  )
}
