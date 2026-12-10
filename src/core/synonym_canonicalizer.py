#!/usr/bin/env python3
"""
Token-Boundary Synonym Canonicalizer
====================================
Loads active `synonym_lemmas` + verified `synonym_terms` (`is_active=True`,
`is_verified=True`) and maps variant tokens to their canonical primary token(s)
strictly at token boundaries (never blind mid-word substring replacement).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.core.fresh_implementations import ThaiTextProcessor, create_standard_name_cleaner, tokenize_thai


class SynonymCanonicalizer:
    """Deterministic, longest-match token-boundary synonym canonicalizer."""

    def __init__(self, mapping: Optional[Dict[Tuple[str, ...], Tuple[str, ...]]] = None):
        self.mapping: Dict[Tuple[str, ...], Tuple[str, ...]] = mapping or {}
        # Precompute sorted phrase lengths descending for longest-match greedy scan
        self._lengths: List[int] = sorted(
            {len(k) for k in self.mapping.keys() if k},
            reverse=True,
        )
        # Bidirectional lookup for search expansion: lowercased term -> set of sibling terms
        self.term_groups: Dict[str, List[str]] = {}

    @classmethod
    def from_db_rows(
        cls,
        lemmas: Iterable[Dict],
        terms: Iterable[Dict],
        processor: Optional[ThaiTextProcessor] = None,
    ) -> "SynonymCanonicalizer":
        """Build canonicalizer from `synonym_lemmas` and `synonym_terms` rows."""
        proc = processor or create_standard_name_cleaner()

        active_lemmas = {
            row["id"]: row
            for row in (lemmas or [])
            if row.get("id") and row.get("is_active", True)
        }
        if not active_lemmas:
            return cls()

        terms_by_lemma: Dict[str, List[Dict]] = {}
        for t in (terms or []):
            lid = t.get("lemma_id")
            if lid in active_lemmas and t.get("is_verified") is True and (t.get("term") or "").strip():
                terms_by_lemma.setdefault(lid, []).append(t)

        mapping: Dict[Tuple[str, ...], Tuple[str, ...]] = {}
        term_groups: Dict[str, List[str]] = {}

        for lid, lemma in active_lemmas.items():
            verified_terms = terms_by_lemma.get(lid, [])
            if not verified_terms:
                continue

            primary_row = next((t for t in verified_terms if t.get("is_primary")), None)
            canonical_text = (primary_row["term"] if primary_row else lemma.get("name_th") or "").strip()
            canonical_tokens = tuple(tokenize_thai(proc.process(canonical_text)))
            if not canonical_tokens:
                continue

            group_strings = []
            for candidate in [canonical_text] + [t["term"].strip() for t in verified_terms]:
                if candidate and candidate not in group_strings:
                    group_strings.append(candidate)

            for s in group_strings:
                term_groups[s.lower()] = group_strings

            for t in verified_terms:
                variant_tokens = tuple(tokenize_thai(proc.process(t["term"])))
                if not variant_tokens or variant_tokens == canonical_tokens:
                    continue
                mapping[variant_tokens] = canonical_tokens

        instance = cls(mapping=mapping)
        instance.term_groups = term_groups
        return instance

    def canonicalize_tokens(self, tokens: Sequence[str]) -> List[str]:
        """Replace matched variant token sequences with canonical tokens."""
        if not tokens:
            return []
        if not self.mapping:
            return [t.lower() for t in tokens]

        lowered = [t.lower() for t in tokens]
        out: List[str] = []
        i = 0
        n = len(lowered)

        while i < n:
            matched = False
            for span in self._lengths:
                if i + span > n:
                    continue
                window = tuple(lowered[i:i + span])
                replacement = self.mapping.get(window)
                if replacement is not None:
                    out.extend(replacement)
                    i += span
                    matched = True
                    break
            if not matched:
                out.append(lowered[i])
                i += 1

        return out

    def expand_query_terms(self, query: str) -> List[str]:
        """Return verified sibling terms for search expansion, preserving original first."""
        q = (query or "").strip()
        if not q:
            return []
        siblings = self.term_groups.get(q.lower())
        if not siblings:
            return [q]
        ordered = [q]
        for s in siblings:
            if s.lower() != q.lower():
                ordered.append(s)
        return ordered
