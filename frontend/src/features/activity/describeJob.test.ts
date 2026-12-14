import { describe, expect, it } from 'vitest'

import type { JobListItem } from '@/api'

import { jobDocumentName, jobKind, latestMatch } from './describeJob'

function job(overrides: Partial<JobListItem>): JobListItem {
  return {
    id: 1,
    queue: 'extract',
    task: 'process_document',
    document_id: null,
    document_name: null,
    mode: 'match',
    status: 'succeeded',
    stage: null,
    done: 0,
    total: 0,
    error: null,
    created_at: null,
    ...overrides,
  }
}

describe('jobKind', () => {
  it('names each kind of upload by what was asked of it', () => {
    expect(jobKind(job({ mode: 'match' }))).toBe('Upload and match')
    expect(jobKind(job({ mode: 'store' }))).toBe('Upload and store')
    expect(jobKind(job({ mode: 'comments' }))).toBe('Read comments')
  })

  it('calls a match a match', () => {
    expect(jobKind(job({ task: 'match_document', mode: null, document_id: 7 }))).toBe('Match')
  })
})

describe('jobDocumentName', () => {
  const names = new Map([[7, 'Customer URS.docx']])

  it('uses the file name an upload carries', () => {
    expect(jobDocumentName(job({ document_name: 'New Spec.docx' }), names)).toBe('New Spec.docx')
  })

  it('looks a matched document up by its id', () => {
    expect(jobDocumentName(job({ task: 'match_document', document_id: 7 }), names)).toBe(
      'Customer URS.docx',
    )
  })

  it('falls back to the number when the document is not in the list', () => {
    expect(jobDocumentName(job({ task: 'match_document', document_id: 99 }), names)).toBe(
      'Document #99',
    )
  })
})

describe('latestMatch', () => {
  const jobs = [
    job({ id: 9, task: 'match_document', document_id: 7, status: 'running' }),
    job({ id: 8, task: 'match_document', document_id: 5, status: 'succeeded' }),
    job({ id: 6, task: 'match_document', document_id: 7, status: 'failed' }),
    job({ id: 4, task: 'match_document', document_id: 7, status: 'succeeded' }),
    job({ id: 3, task: 'process_document', document_id: 7, status: 'succeeded' }),
  ]

  it('is the newest match of that document that finished', () => {
    expect(latestMatch(jobs, 7)?.id).toBe(4)
  })

  it('ignores other documents, unfinished and failed matches, and uploads', () => {
    expect(latestMatch(jobs, 5)?.id).toBe(8)
    expect(latestMatch(jobs.slice(0, 3), 7)).toBeUndefined()
    expect(latestMatch([], 7)).toBeUndefined()
  })
})
