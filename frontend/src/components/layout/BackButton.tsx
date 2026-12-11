import { useLocation, useNavigate } from 'react-router-dom'

import { Button } from '@/components/ui'

interface BackButtonProps {
  /** Where to go when there is no earlier page in this tab (a page opened from a link or bookmark). */
  fallback: string
}

/**
 * Goes back to the page the person was just on. The browser's own Back button does the same,
 * but people look for one on the page. A page opened directly has no earlier page here, so it
 * goes to `fallback` instead of leaving the app.
 */
export function BackButton({ fallback }: BackButtonProps) {
  const navigate = useNavigate()
  const location = useLocation()
  // 'default' is the key of the first page of a visit: nothing of ours comes before it.
  const hasEarlierPage = location.key !== 'default'

  return (
    <Button
      variant="ghost"
      onClick={() => void (hasEarlierPage ? navigate(-1) : navigate(fallback, { replace: true }))}
    >
      <span aria-hidden="true">←</span> Back
    </Button>
  )
}
