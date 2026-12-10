import { useQuery } from '@tanstack/react-query'

import { getMasterDatabase, queryKeys } from '@/api'

/** Row counts of the master workbook. They change only when someone edits the file, so no polling. */
export function useMasterDatabase() {
  return useQuery({ queryKey: queryKeys.masterDatabase, queryFn: getMasterDatabase })
}
