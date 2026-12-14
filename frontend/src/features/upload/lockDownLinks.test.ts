// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { lockDownLinks } from './lockDownLinks'

function render(html: string): HTMLElement {
  const root = document.createElement('div')
  root.innerHTML = html
  lockDownLinks(root)
  return root
}

describe('lockDownLinks', () => {
  it('opens web and mail links in a new tab without a way back', () => {
    const root = render('<a href="https://example.com">a</a><a href="mailto:x@y.z">b</a>')
    for (const link of root.querySelectorAll('a')) {
      expect(link.getAttribute('target')).toBe('_blank')
      expect(link.getAttribute('rel')).toBe('noopener noreferrer')
    }
  })

  it('keeps a link to a spot in the same file', () => {
    const root = render('<a href="#section">x</a>')
    expect(root.querySelector('a')?.getAttribute('href')).toBe('#section')
  })

  it('strips every other kind of address, however it is spelled', () => {
    const root = render(
      '<a href="javascript:alert(1)">1</a><a href=" JavaScript:alert(1)">2</a>' +
        '<a href="file:///C:/secret.txt">3</a><a href="data:text/html,x">4</a><a>5</a>',
    )
    for (const link of root.querySelectorAll('a')) expect(link.hasAttribute('href')).toBe(false)
  })
})
