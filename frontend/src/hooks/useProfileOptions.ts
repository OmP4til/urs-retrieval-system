import { useQuery } from '@tanstack/react-query'

import { getProfileOptions, queryKeys } from '@/api'

/** What the customer and machine type fields offer. */
export function useProfileOptions() {
  return useQuery({ queryKey: queryKeys.profileOptions, queryFn: getProfileOptions })
}
