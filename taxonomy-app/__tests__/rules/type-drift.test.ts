/**
 * Rule 8 (AGENTS.md): the hand-written domain types in types/index.ts must cover every column of the
 * generated *Row type with a compatible type. Enforced by `tsc --noEmit`, not by jest — jest compiles
 * with SWC and never type-checks. When a migration adds or retypes a column and `npm run gen:types` runs,
 * the matching line below stops compiling until the domain type catches up.
 */
import type {
  AuditLog,
  ImportRecord,
  KeywordRule,
  Product,
  ProductAttribute,
  ProductCategorySuggestion,
  ReviewHistory,
  SimilarityMatch,
  SynonymTerm,
  Tables,
  TaxonomyNode
} from '@/types'

type MissingColumns<Domain, Row> = Exclude<keyof Row, keyof Domain>
type IncompatibleColumns<Domain, Row> = {
  [K in keyof Row & keyof Domain]: [Row[K]] extends [Domain[K]] ? never : K
}[keyof Row & keyof Domain]
type Drift<Domain, Row> = MissingColumns<Domain, Row> | IncompatibleColumns<Domain, Row>
type NoDrift<T extends never> = T

export type TypeDriftChecks = [
  NoDrift<Drift<TaxonomyNode, Tables<'taxonomy_nodes'>>>,
  NoDrift<Drift<Product, Tables<'products'>>>,
  NoDrift<Drift<ProductAttribute, Tables<'product_attributes'>>>,
  NoDrift<Drift<KeywordRule, Tables<'keyword_rules'>>>,
  NoDrift<Drift<SynonymTerm, Tables<'synonym_terms'>>>,
  NoDrift<Drift<ProductCategorySuggestion, Tables<'product_category_suggestions'>>>,
  NoDrift<Drift<ImportRecord, Tables<'imports'>>>,
  NoDrift<Drift<AuditLog, Tables<'audit_logs'>>>,
  NoDrift<Drift<SimilarityMatch, Tables<'similarity_matches'>>>,
  NoDrift<Drift<ReviewHistory, Tables<'review_history'>>>
]

describe('Rule 8: domain types cover their generated rows', () => {
  it('is enforced at compile time by tsc --noEmit (see the NoDrift checks above)', () => {
    expect(true).toBe(true)
  })
})
