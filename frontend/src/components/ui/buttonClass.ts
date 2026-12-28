import { cx } from '@/lib/cx'

import styles from './Button.module.css'

export interface ButtonAppearance {
  variant?: 'primary' | 'secondary' | 'ghost'
}

/** The look shared by buttons and the links that are styled as buttons. */
export function buttonClass(
  variant: ButtonAppearance['variant'] = 'secondary',
  className?: string,
): string {
  return cx(styles.button, styles[variant], className)
}
