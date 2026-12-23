import { describe, expect, it } from 'vitest'

import type { FeedbackVerdict } from '@/api'
import { makeRow } from '@/test/fixtures'

import { applyVerdicts, isJudgeable, type JudgeableRow } from './useFeedback'

const row = (id: number, matched: string): JudgeableRow =>
  makeRow({
    requirement_id: id,
    layer: 'historical',
    matched_requirement: matched,
  }) as JudgeableRow

const verdict = (id: number, matched: string, kind: 'correct' | 'incorrect'): FeedbackVerdict => ({
  requirement_id: id,
  matched_requirement: matched,
  verdict: kind,
  layer: 'historical',
  author: 'Asha',
  created_at: null,
})

describe('applyVerdicts', () => {
  it('adds a verdict for each row', () => {
    const result = applyVerdicts([], [row(1, 'a'), row(2, 'b')], 'incorrect')
    expect(result.map((v) => [v.requirement_id, v.verdict])).toEqual([
      [1, 'incorrect'],
      [2, 'incorrect'],
    ])
  })

  it('replaces the verdict already given on the same requirement and match', () => {
    const result = applyVerdicts([verdict(1, 'a', 'correct')], [row(1, 'a')], 'incorrect')
    expect(result).toHaveLength(1)
    expect(result[0]).toMatchObject({ requirement_id: 1, verdict: 'incorrect', author: null })
  })

  it('leaves verdicts on other requirements, and on other matches of the same requirement', () => {
    const before = [verdict(1, 'other match', 'correct'), verdict(2, 'a', 'correct')]
    expect(applyVerdicts(before, [row(1, 'a')], 'incorrect')).toHaveLength(3)
  })

  it('removes the verdict when it is withdrawn', () => {
    const before = [verdict(1, 'a', 'incorrect'), verdict(2, 'b', 'correct')]
    expect(applyVerdicts(before, [row(1, 'a')], 'cleared')).toEqual([verdict(2, 'b', 'correct')])
  })

  it('does not change the list it was given', () => {
    const before = [verdict(1, 'a', 'correct')]
    applyVerdicts(before, [row(1, 'a')], 'incorrect')
    expect(before[0]?.verdict).toBe('correct')
  })
})

describe('isJudgeable', () => {
  it('needs a stored requirement and a candidate match from one of the two layers', () => {
    expect(
      isJudgeable(makeRow({ requirement_id: 1, layer: 'master', matched_requirement: 'x' })),
    ).toBe(true)
    expect(
      isJudgeable(makeRow({ requirement_id: 1, layer: 'historical', matched_requirement: 'x' })),
    ).toBe(true)
    expect(
      isJudgeable(makeRow({ requirement_id: null, layer: 'historical', matched_requirement: 'x' })),
    ).toBe(false)
    expect(
      isJudgeable(makeRow({ requirement_id: 1, layer: 'none', matched_requirement: 'x' })),
    ).toBe(false)
    expect(
      isJudgeable(makeRow({ requirement_id: 1, layer: 'historical', matched_requirement: '' })),
    ).toBe(false)
    expect(
      isJudgeable(
        makeRow({
          requirement_id: 1,
          layer: 'historical',
          matched_requirement: 'x',
          error: 'boom',
        }),
      ),
    ).toBe(false)
  })
})
