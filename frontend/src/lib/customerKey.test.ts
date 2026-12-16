import { describe, expect, it } from 'vitest'

import { customerKey } from './customerKey'

describe('customerKey', () => {
  it('ignores case, spacing and punctuation', () => {
    expect(customerKey('Cipla Ltd.')).toBe(customerKey(' cipla  ltd '))
  })

  it('keeps different customers apart, in any alphabet', () => {
    expect(customerKey('Cipla')).not.toBe(customerKey('Zydus'))
    expect(customerKey('Müller')).toBe('müller')
  })
})
