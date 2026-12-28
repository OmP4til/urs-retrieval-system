import type { AnchorHTMLAttributes } from 'react'

import { buttonClass, type ButtonAppearance } from './buttonClass'

/** A plain link that looks like a button, for something the browser should save: a file. */
export function ButtonAnchor({
  variant,
  className,
  ...rest
}: AnchorHTMLAttributes<HTMLAnchorElement> & ButtonAppearance) {
  // The caller supplies the text and the address.
  // eslint-disable-next-line jsx-a11y/anchor-has-content
  return <a className={buttonClass(variant, className)} {...rest} />
}
