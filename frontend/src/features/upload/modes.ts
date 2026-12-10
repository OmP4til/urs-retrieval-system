import type { Mode } from '@/api'

export interface ModeOption {
  value: Mode
  label: string
  description: string
}

export const MODE_OPTIONS: readonly ModeOption[] = [
  {
    value: 'match',
    label: 'Extract and match',
    description: 'Read the document, store its requirements, and find which are already answered.',
  },
  {
    value: 'store',
    label: 'Extract and store',
    description: 'Read the document and add its requirements to the library, without matching.',
  },
  {
    value: 'comments',
    label: 'Comments and responses',
    description: "List the reviewers' comments and who wrote them. Nothing is stored.",
  },
]
