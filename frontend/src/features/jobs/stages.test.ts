import { describe, expect, it } from 'vitest'

import { makeJob } from '@/test/fixtures'

import { describeProgress, hasMeasurableProgress, jobTitle } from './stages'

describe('describeProgress', () => {
  it('says what each stage is doing in plain words', () => {
    expect(describeProgress(makeJob({ stage: 'parsing' }))).toBe('Reading the document')
    expect(describeProgress(makeJob({ stage: 'storing' }))).toBe('Saving the requirements')
    expect(describeProgress(makeJob({ stage: 'master' }))).toBe('Checking the master database')
    expect(describeProgress(makeJob({ stage: 'historical' }))).toBe('Searching previous documents')
  })

  it('says it is starting before the first stage is reported', () => {
    expect(describeProgress(makeJob({ stage: null }))).toBe('Starting')
  })

  it('falls back to the raw name for a stage it has no words for', () => {
    expect(describeProgress(makeJob({ stage: 'ocr_page' }))).toBe('ocr_page')
  })

  it('describes waiting and the final states', () => {
    expect(describeProgress(makeJob({ status: 'queued' }))).toBe(
      'Waiting for a worker to pick this up',
    )
    expect(describeProgress(makeJob({ status: 'succeeded' }))).toBe('Finished')
    expect(describeProgress(makeJob({ status: 'failed' }))).toBe('Failed')
    expect(describeProgress(makeJob({ status: 'cancelled' }))).toBe('Cancelled')
  })
})

describe('jobTitle', () => {
  it('names an upload job after its file', () => {
    const job = makeJob({ task: 'process_document', document_name: 'Spec.docx', mode: 'match' })
    expect(jobTitle(job)).toBe('Processing Spec.docx')
  })

  it('words a comments job differently', () => {
    const job = makeJob({ task: 'process_document', document_name: 'Spec.docx', mode: 'comments' })
    expect(jobTitle(job)).toBe('Reading comments in Spec.docx')
  })

  it('names a match job after its document id', () => {
    expect(jobTitle(makeJob({ task: 'match_document', document_id: 6032 }))).toBe(
      'Matching document #6032',
    )
  })

  it('falls back to the job number for an unknown task', () => {
    expect(jobTitle(makeJob({ task: 'something_new', id: 9 }))).toBe('Job #9')
  })
})

describe('hasMeasurableProgress', () => {
  it('is true only while running with a real total', () => {
    expect(hasMeasurableProgress(makeJob({ status: 'running', total: 20 }))).toBe(true)
    expect(hasMeasurableProgress(makeJob({ status: 'running', total: 1 }))).toBe(false)
    expect(hasMeasurableProgress(makeJob({ status: 'running', total: 0 }))).toBe(false)
    expect(hasMeasurableProgress(makeJob({ status: 'queued', total: 20 }))).toBe(false)
  })
})
