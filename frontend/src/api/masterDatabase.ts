import { request } from './client'
import type { MasterDatabaseStats } from './types'

export function getMasterDatabase(): Promise<MasterDatabaseStats> {
  return request<MasterDatabaseStats>('/master-database')
}
