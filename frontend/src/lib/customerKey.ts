/**
 * What makes two spellings the same customer: letters and digits, ignoring case. The server
 * applies the same rule when it files a name (utils/document_profiles.py).
 */
export function customerKey(name: string): string {
  return name.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '')
}
