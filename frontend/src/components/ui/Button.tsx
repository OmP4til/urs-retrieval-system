import type { AnchorHTMLAttributes, ButtonHTMLAttributes } from 'react'
import { Link, type LinkProps } from 'react-router-dom'

import { cx } from '@/lib/cx'

import styles from './Button.module.css'

type Variant = 'primary' | 'secondary' | 'ghost'

interface Appearance {
  variant?: Variant
}

export function Button({
  variant = 'secondary',
  className,
  type = 'button',
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & Appearance) {
  return <button type={type} className={cx(styles.button, styles[variant], className)} {...rest} />
}

/** A link that looks like a button, for navigation that should read as an action. */
export function ButtonLink({ variant = 'secondary', className, ...rest }: LinkProps & Appearance) {
  return <Link className={cx(styles.button, styles[variant], className)} {...rest} />
}

/** A plain link that looks like a button, for something the browser should save: a file. */
export function ButtonAnchor({
  variant = 'secondary',
  className,
  ...rest
}: AnchorHTMLAttributes<HTMLAnchorElement> & Appearance) {
  // The caller supplies the text and the address.
  // eslint-disable-next-line jsx-a11y/anchor-has-content
  return <a className={cx(styles.button, styles[variant], className)} {...rest} />
}
