import '@testing-library/jest-dom/vitest'

import { cleanup } from '@testing-library/react'
import { afterEach } from 'vitest'

// Component tests render into a shared document; clear it between tests.
afterEach(() => {
  if (typeof document !== 'undefined') cleanup()
})
