import { Link } from 'react-router-dom'

import { EmptyState } from '@/components/ui'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'

export function NotFoundPage() {
  useDocumentTitle('Page not found')
  return (
    <EmptyState title="Page not found">
      <Link to="/">Back to upload</Link>
    </EmptyState>
  )
}
