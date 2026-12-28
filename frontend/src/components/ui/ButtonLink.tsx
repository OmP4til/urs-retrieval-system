import { Link, type LinkProps } from 'react-router-dom'

import { buttonClass, type ButtonAppearance } from './buttonClass'

/** A link that looks like a button, for navigation that should read as an action. */
export function ButtonLink({ variant, className, ...rest }: LinkProps & ButtonAppearance) {
  return <Link className={buttonClass(variant, className)} {...rest} />
}
