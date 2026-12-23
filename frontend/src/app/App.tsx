import { QueryClientProvider } from '@tanstack/react-query'
import { useState } from 'react'
import { RouterProvider } from 'react-router-dom'

import { AuthGate } from '@/features/auth'

import { createQueryClient } from './queryClient'
import { router } from './router'

export function App() {
  // Created once per app, not per render: a new client would throw the cache away.
  const [queryClient] = useState(createQueryClient)

  return (
    <QueryClientProvider client={queryClient}>
      <AuthGate>
        <RouterProvider router={router} />
      </AuthGate>
    </QueryClientProvider>
  )
}
