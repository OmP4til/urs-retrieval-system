import { useState } from 'react'
import { Link } from 'react-router-dom'

import { Button, Card, EmptyState, ErrorBanner, PageHeader, Skeleton } from '@/components/ui'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'
import { pluralize } from '@/lib/format'

import { DocumentRow } from './DocumentRow'
import styles from './DocumentsPage.module.css'
import { MasterDatabaseCard } from './MasterDatabaseCard'
import { useDocuments } from './useDocuments'

export function DocumentsPage() {
  useDocumentTitle('Documents')
  const documents = useDocuments()
  const [search, setSearch] = useState('')

  const needle = search.trim().toLowerCase()
  const visible = (documents.data ?? []).filter((doc) =>
    `${doc.name}\n${doc.customer ?? ''}`.toLowerCase().includes(needle),
  )
  const totalRequirements = (documents.data ?? []).reduce(
    (sum, doc) => sum + doc.requirement_count,
    0,
  )

  return (
    <div className={styles.page}>
      <PageHeader
        title="Documents"
        subtitle="Every document that has been processed. Their requirements are what new documents are matched against."
      />

      <MasterDatabaseCard />

      {documents.isPending ? <Skeleton label="Loading documents" rows={6} /> : null}

      {documents.isError ? (
        <ErrorBanner
          title="Could not load the documents"
          action={<Button onClick={() => void documents.refetch()}>Try again</Button>}
        >
          {documents.error.message}
        </ErrorBanner>
      ) : null}

      {documents.isSuccess && documents.data.length === 0 ? (
        <EmptyState title="No documents yet">
          <Link to="/">Upload one</Link> to start building the library.
        </EmptyState>
      ) : null}

      {documents.isSuccess && documents.data.length > 0 ? (
        <Card>
          <div className={styles.toolbar}>
            <label className={styles.search}>
              <span className="visually-hidden">Search documents by name or customer</span>
              <input
                type="search"
                placeholder="Search by name or customer"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
              />
            </label>
            <p className={styles.summary} aria-live="polite">
              {pluralize(documents.data.length, 'document')} ·{' '}
              {pluralize(totalRequirements, 'requirement')}
            </p>
          </div>

          {visible.length === 0 ? (
            <EmptyState title="No document matches that search" />
          ) : (
            <div className={styles.scroll} role="region" aria-label="Documents table" tabIndex={0}>
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th scope="col">Document</th>
                    <th scope="col">Customer</th>
                    <th scope="col">Machine type</th>
                    <th scope="col" className={styles.number}>
                      Requirements
                    </th>
                    <th scope="col">
                      <span className="visually-hidden">Details</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {visible.map((doc) => (
                    <DocumentRow key={doc.id} document={doc} />
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      ) : null}
    </div>
  )
}
