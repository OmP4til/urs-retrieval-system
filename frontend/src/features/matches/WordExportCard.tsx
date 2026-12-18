import { useId, useState } from 'react'

import { wordExportFileUrl, type WordExport, type WordExportStyle } from '@/api'
import { ButtonAnchor, ErrorBanner, Notice, Spinner } from '@/components/ui'
import { pluralize } from '@/lib/format'

import styles from './WordExportCard.module.css'
import { useWordExport } from './useWordExport'

/** One sentence on where the responses will go. */
function describe(plan: WordExport): string {
  const parts: string[] = []
  if (plan.in_column > 0) {
    const columns = plan.columns.map((name) => `“${name}”`).join(', ')
    parts.push(`${pluralize(plan.in_column, 'response')} into the ${columns} column`)
  }
  if (plan.as_comments > 0) {
    parts.push(`${pluralize(plan.as_comments, 'response')} as Word comments`)
  }
  if (plan.already_there > 0) {
    parts.push(`${pluralize(plan.already_there, 'response')} already in the file`)
  }
  return parts.join(', ')
}

/**
 * Download the customer's own Word file with the saved responses written into it: into the
 * supplier's answer column where the table has one, as comments on the requirement otherwise.
 */
export function WordExportCard({ documentId }: { documentId: number }) {
  // Open from the start: a closed line is easy to miss, and what it says is what to do next.
  const [open, setOpen] = useState(true)
  const [style, setStyle] = useState<WordExportStyle>('auto')
  const name = useId()
  const plan = useWordExport(documentId, style, open)

  return (
    <details
      className={styles.card}
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>Download the Word file with your responses in it</summary>

      <div className={styles.body}>
        {plan.isPending ? <Spinner label="Checking what will be written" /> : null}
        {plan.isError ? (
          <ErrorBanner title="Could not check the Word file">{plan.error.message}</ErrorBanner>
        ) : null}

        {plan.data && !plan.data.available ? (
          <>
            <Notice tone="warning">{plan.data.message}</Notice>
            <div>
              <ButtonAnchor href="/">Go to the upload page</ButtonAnchor>
            </div>
          </>
        ) : null}

        {plan.data?.available ? (
          <>
            <p className={styles.summary}>
              {plan.data.responses === 0
                ? 'No responses are saved yet. Write some in the tables below, then come back.'
                : `${pluralize(plan.data.responses, 'saved response')}: ${describe(plan.data)}.`}
            </p>

            <fieldset className={styles.choice}>
              <legend>Where should the responses go?</legend>
              <label>
                <input
                  type="radio"
                  name={name}
                  checked={style === 'auto'}
                  onChange={() => setStyle('auto')}
                />
                <span>
                  <strong>Where the file asks for them</strong> (recommended): in the supplier’s
                  column (such as “Vendor Remarks”) of tables that have one, as comments on the
                  requirement everywhere else.
                </span>
              </label>
              <label>
                <input
                  type="radio"
                  name={name}
                  checked={style === 'comments'}
                  onChange={() => setStyle('comments')}
                />
                <span>
                  <strong>Always as Word comments</strong>, even where there is a column.
                </span>
              </label>
            </fieldset>

            {plan.data.unplaced.length > 0 ? (
              <Notice tone="warning">
                <p>
                  {pluralize(plan.data.unplaced.length, 'response')} could not be found in the Word
                  file, so {plan.data.unplaced.length === 1 ? 'it is' : 'they are'} not in the
                  download. Add {plan.data.unplaced.length === 1 ? 'it' : 'them'} by hand:
                </p>
                <ul className={styles.unplaced}>
                  {plan.data.unplaced.map((item) => (
                    <li key={item.requirement_id}>
                      {item.text || `Requirement ${item.requirement_id}`}
                    </li>
                  ))}
                </ul>
              </Notice>
            ) : null}

            {plan.data.responses > plan.data.unplaced.length ? (
              <div>
                <ButtonAnchor
                  variant="primary"
                  href={wordExportFileUrl(documentId, style)}
                  download
                >
                  Download the Word file
                </ButtonAnchor>
              </div>
            ) : null}
          </>
        ) : null}
      </div>
    </details>
  )
}
