import { useMutation } from '@tanstack/react-query'

import { matchDocument } from '@/api'

/** Queue a match of a stored document. The caller follows the job it returns. */
export function useMatchDocument() {
  return useMutation({ mutationFn: matchDocument })
}
