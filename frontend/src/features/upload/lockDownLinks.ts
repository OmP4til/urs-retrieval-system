/**
 * A Word file can hold links, and this one came from somebody else. After it is drawn, a link
 * keeps its address only if that is a web or mail address or a spot in the same file; it then
 * opens in a new tab with no way back to the app. Anything else (a `javascript:` address, a
 * file path) is left as plain text.
 */
const SAFE_ADDRESS = /^(https?:|mailto:|#)/i

export function lockDownLinks(root: ParentNode): void {
  for (const link of root.querySelectorAll('a')) {
    const address = link.getAttribute('href') ?? ''
    if (!SAFE_ADDRESS.test(address.trim())) {
      link.removeAttribute('href')
      continue
    }
    link.setAttribute('target', '_blank')
    link.setAttribute('rel', 'noopener noreferrer')
  }
}
