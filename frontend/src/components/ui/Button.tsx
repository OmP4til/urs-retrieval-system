import type { ButtonHTMLAttributes } from 'react'

import { buttonClass, type ButtonAppearance } from './buttonClass'

export function Button({
  variant,
  className,
  type = 'button',
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & ButtonAppearance) {
  return <button type={type} className={buttonClass(variant, className)} {...rest} />
}
