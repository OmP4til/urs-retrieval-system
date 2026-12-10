import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import './styles/tokens.css'
import './styles/base.css'

import { App } from './app/App'

const container = document.getElementById('root')
if (!container) throw new Error('index.html has no #root element to mount the app into.')

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
