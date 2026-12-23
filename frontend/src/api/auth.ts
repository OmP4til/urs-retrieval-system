import { request } from './client'
import type { Session } from './types'

const postJson = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export interface Credentials {
  email: string
  password: string
}

/** Who is signed in; `user` is null when nobody is. */
export function getSession(): Promise<Session> {
  return request<Session>('/auth/session')
}

export function signIn({ email, password }: Credentials): Promise<Session> {
  return request<Session>('/auth/login', postJson({ email, password }))
}

/** Create an account and sign in. The server decides which addresses may have one. */
export function register({
  name,
  email,
  password,
}: Credentials & { name: string }): Promise<Session> {
  return request<Session>('/auth/register', postJson({ name, email, password }))
}

export function signOut(): Promise<null> {
  return request<null>('/auth/logout', { method: 'POST' })
}

/** Change your own password. Everywhere else you are signed in is signed out. */
export function changePassword(current: string, next: string): Promise<null> {
  return request<null>(
    '/auth/password',
    postJson({ current_password: current, new_password: next }),
  )
}
