import { createBrowserRouter } from 'react-router-dom'

import { ActivityPage } from '@/features/activity'
import { AccountMenu, AccountPage } from '@/features/auth'
import { AppShell } from '@/components/layout'
import { DocumentPage, DocumentsPage } from '@/features/documents'
import { JobPage } from '@/features/jobs'
import { UploadPage } from '@/features/upload'

import { NotFoundPage } from './NotFoundPage'

/** Every address the app answers. Each page lives in its feature; this only wires them up. */
export const router = createBrowserRouter([
  {
    element: <AppShell account={<AccountMenu />} />,
    children: [
      { path: '/', element: <UploadPage /> },
      { path: '/jobs/:jobId', element: <JobPage /> },
      { path: '/activity', element: <ActivityPage /> },
      { path: '/documents', element: <DocumentsPage /> },
      { path: '/documents/:documentId', element: <DocumentPage /> },
      { path: '/account', element: <AccountPage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
])
