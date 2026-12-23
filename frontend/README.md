# URS Response - web app

React 19 + TypeScript + Vite. The screens for uploading a requirements document,
following its processing live, reviewing the three result tables, and browsing stored
documents. It talks to the FastAPI service in `../api` (see `../docs/API_CONTRACT.md`).

## Commands

| Command                            | What it does                                                                    |
| ---------------------------------- | ------------------------------------------------------------------------------- |
| `npm install`                      | Install dependencies                                                            |
| `npm run dev`                      | Dev server on http://localhost:5173; `/api` is proxied to http://127.0.0.1:8000 |
| `npm run build`                    | Typecheck, then build to `dist/` (the API serves this)                          |
| `npm run check`                    | Typecheck + lint + format check + tests. Must pass before committing            |
| `npm run lint` / `format` / `test` | The pieces of `check`, individually                                             |

Set `VITE_API_TARGET` to point the dev proxy at a different API.

## Layout

```
src/
  app/            providers, router, not-found page
  api/            the only code that calls the server (client, types, one file per resource)
  features/
    upload/         choose a file, mode, force; client-side validation
    jobs/           follow a job live (event stream), progress, upload summary, comments view
    matches/        the three result tables, editable responses, CSV export
    documents/      document list and the requirements/comments viewer
    activity/       what has been uploaded and matched
    auth/           sign-in, creating an account, changing a password
  components/
    ui/             Button, Card, ProgressBar, Metric, ...: no knowledge of app data
    layout/         app shell, header, health light
  hooks/          shared hooks
  lib/            pure helpers: csv, format, sort, storage, download
  styles/         tokens.css (the Glatt palette), base.css
  test/           setup, fixtures, a fake EventSource
```

Each feature exposes only what is in its `index.ts`; other code imports from there.
The rules (and which are enforced by ESLint) are listed under _The frontend_ in
`../CLAUDE.md`.

## Where things are saved

- Job results, documents and requirements: on the server.
- A reviewer's responses in the result tables: on the server too (`urs_jobs`), saved a
  moment after typing stops or when the box loses focus, and pushed live to everyone
  viewing the same document over a WebSocket. Each carries a version; if someone else
  saved first, the cell shows both versions and the reviewer chooses.
  Every version is kept: the cell's History button lists them, and Restore brings an old
  one back as a new version.
- Who is signed in: on the server. The browser holds a cookie that scripts cannot read, so the
  app asks `/api/auth/session` who it is talking to (`hooks/useSession.ts`). If a session ends
  while a page is open, a sign-in box appears over the page and nothing typed is lost.
