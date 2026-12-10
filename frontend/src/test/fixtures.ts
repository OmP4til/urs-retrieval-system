import type { Job, MatchResult, MatchRow } from '@/api'

export function makeRow(overrides: Partial<MatchRow> = {}): MatchRow {
  return {
    requirement: 'The system shall log every alarm.',
    requirement_id: null,
    category: 'control',
    priority: 'critical',
    layer: 'none',
    accepted: false,
    matched_requirement: '',
    match_source: '-',
    comments: '-',
    similarity: 0,
    match_type: '-',
    deviation_id: null,
    error: null,
    ...overrides,
  }
}

/** One row in each table, deliberately out of similarity order within each. */
export function makeMatchResult(): MatchResult {
  return {
    document: { id: 6032, name: 'GLATT copy.docx' },
    counts: { total: 6, deviation: 1, historical: 3, no_match: 2 },
    deviation: [
      makeRow({
        requirement: 'Loading device shall lift the bin.',
        requirement_id: 101,
        layer: 'master',
        accepted: true,
        matched_requirement: 'Lifting device provided.',
        match_source: 'Master DB (DEV-0003)',
        comments: 'Agreed: supplied as standard.',
        similarity: 0.73,
      }),
    ],
    historical: [
      makeRow({
        requirement: 'Weak historical one.',
        requirement_id: 102,
        layer: 'historical',
        accepted: true,
        matched_requirement: 'old weak',
        match_source: 'Old.docx',
        comments: 'No comments',
        similarity: 0.61,
      }),
      makeRow({
        requirement: 'Strong historical one.',
        requirement_id: 103,
        layer: 'historical',
        accepted: true,
        matched_requirement: 'old strong',
        match_source: 'Old.docx',
        comments: '[Asha] We comply',
        similarity: 0.98,
      }),
      makeRow({
        requirement: 'Middle historical one.',
        requirement_id: 104,
        layer: 'historical',
        accepted: true,
        matched_requirement: 'old mid',
        match_source: 'Older.docx',
        comments: 'No comments',
        similarity: 0.8,
      }),
    ],
    no_match: [
      makeRow({ requirement: '-20 C storage shall be possible.', requirement_id: 105 }),
      makeRow({ requirement: 'Second unmatched requirement.', requirement_id: 106 }),
    ],
  }
}

export function makeJob(overrides: Partial<Job> = {}): Job {
  return {
    id: 15,
    queue: 'match',
    task: 'match_document',
    document_id: 6032,
    document_name: null,
    mode: null,
    status: 'running',
    stage: 'master',
    done: 5,
    total: 20,
    error: null,
    ...overrides,
  }
}
