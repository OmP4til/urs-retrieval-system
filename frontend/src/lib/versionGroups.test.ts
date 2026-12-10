import { describe, expect, it } from 'vitest'

import type { ResponseVersion } from '@/api'

import { BURST_WINDOW_MS, groupVersions } from './versionGroups'

const at = (secondsAfterStart: number) =>
  new Date(Date.UTC(2026, 11, 10, 9, 0, 0) + secondsAfterStart * 1000).toISOString()

const version = (
  n: number,
  author: string | null,
  seconds: number,
  text = `v${n}`,
): ResponseVersion => ({
  requirement_id: 7,
  version: n,
  text,
  author,
  saved_at: at(seconds),
})

describe('groupVersions', () => {
  it('returns nothing for an empty history', () => {
    expect(groupVersions([])).toEqual([])
  })

  it('keeps a single version as one group', () => {
    const groups = groupVersions([version(1, 'Asha', 0)])
    expect(groups).toHaveLength(1)
    expect(groups[0]?.latest.version).toBe(1)
  })

  it('folds a burst of saves by one person into one group, keeping the final text', () => {
    // newest first: Asha saved v4 at 30s, v3 at 20s, v2 at 10s, v1 at 0s
    const groups = groupVersions([
      version(4, 'Asha', 30, 'final wording'),
      version(3, 'Asha', 20),
      version(2, 'Asha', 10),
      version(1, 'Asha', 0),
    ])
    expect(groups).toHaveLength(1)
    expect(groups[0]?.latest.text).toBe('final wording')
    expect(groups[0]?.versions.map((v) => v.version)).toEqual([4, 3, 2, 1])
  })

  it('starts a new group when the author changes, so the overwritten answer stands alone', () => {
    const groups = groupVersions([
      version(3, 'Ben', 50, "Ben's overwrite"),
      version(2, 'Asha', 40, "Asha's finished answer"),
      version(1, 'Asha', 30),
    ])
    expect(groups.map((g) => g.latest.text)).toEqual(["Ben's overwrite", "Asha's finished answer"])
    expect(groups[1]?.versions.map((v) => v.version)).toEqual([2, 1])
  })

  it('starts a new group after a long pause by the same person', () => {
    const gap = BURST_WINDOW_MS / 1000 + 1
    const groups = groupVersions([version(2, 'Asha', gap), version(1, 'Asha', 0)])
    expect(groups).toHaveLength(2)
  })

  it('folds saves exactly at the window edge but not beyond it', () => {
    const edge = BURST_WINDOW_MS / 1000
    expect(groupVersions([version(2, 'Asha', edge), version(1, 'Asha', 0)])).toHaveLength(1)
    expect(groupVersions([version(2, 'Asha', edge + 1), version(1, 'Asha', 0)])).toHaveLength(2)
  })

  it('measures the gap between neighbours, so a long steady burst stays one group', () => {
    const groups = groupVersions(
      Array.from({ length: 12 }, (_, i) => version(12 - i, 'Asha', (11 - i) * 100)),
    )
    expect(groups).toHaveLength(1) // 1,100 s in total, but never 100 s between saves
  })

  it('never folds versions with no author together', () => {
    const groups = groupVersions([version(2, null, 10), version(1, null, 0)])
    expect(groups).toHaveLength(2)
  })

  it('does not fold an anonymous version into a named one', () => {
    expect(groupVersions([version(2, 'Asha', 10), version(1, null, 0)])).toHaveLength(2)
    expect(groupVersions([version(2, null, 10), version(1, 'Asha', 0)])).toHaveLength(2)
  })

  it('treats the same name as the same person, and differently spelled names as different', () => {
    expect(groupVersions([version(2, 'Asha', 10), version(1, 'asha', 0)])).toHaveLength(2)
  })

  it('does not change its input', () => {
    const input = [version(2, 'Asha', 10), version(1, 'Asha', 0)]
    const copy = structuredClone(input)
    groupVersions(input)
    expect(input).toEqual(copy)
  })

  it('accepts a custom window', () => {
    expect(groupVersions([version(2, 'Asha', 30), version(1, 'Asha', 0)], 10_000)).toHaveLength(2)
    expect(groupVersions([version(2, 'Asha', 30), version(1, 'Asha', 0)], 60_000)).toHaveLength(1)
  })
})
