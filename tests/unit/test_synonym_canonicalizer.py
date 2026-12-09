"""Unit tests for token-boundary SynonymCanonicalizer."""
from __future__ import annotations

from src.core.fresh_implementations import tokenize_thai
from src.core.synonym_canonicalizer import SynonymCanonicalizer


class TestSynonymCanonicalizer:
    def _sample_canonicalizer(self) -> SynonymCanonicalizer:
        lemmas = [
            {"id": "l1", "name_th": "สแตนเลส", "is_active": True},
            {"id": "l2", "name_th": "โอโม่", "is_active": True},
            {"id": "l3", "name_th": "กลุ่มที่ปิด", "is_active": False},
        ]
        terms = [
            {"lemma_id": "l1", "term": "สแตนเลส", "is_primary": True, "is_verified": True},
            {"lemma_id": "l1", "term": "เลส", "is_primary": False, "is_verified": True},
            {"lemma_id": "l1", "term": "stainless", "is_primary": False, "is_verified": True},
            # Unverified term MUST be ignored
            {"lemma_id": "l1", "term": "พลาสติก", "is_primary": False, "is_verified": False},
            {"lemma_id": "l2", "term": "โอโม่", "is_primary": True, "is_verified": True},
            {"lemma_id": "l2", "term": "omo", "is_primary": False, "is_verified": True},
            # Inactive lemma MUST be ignored
            {"lemma_id": "l3", "term": "หวี", "is_primary": True, "is_verified": True},
            {"lemma_id": "l3", "term": "ไฟฉาย", "is_primary": False, "is_verified": True},
        ]
        return SynonymCanonicalizer.from_db_rows(lemmas, terms)

    def test_canonicalizes_verified_tokens_only(self):
        canon = self._sample_canonicalizer()
        assert canon.canonicalize_tokens(["ช้อน", "เลส"]) == ["ช้อน", "สแตนเลส"]
        assert canon.canonicalize_tokens(["OMO", "900g"]) == tokenize_thai("โอโม่") + ["900g"]

    def test_ignores_unverified_terms_and_inactive_lemmas(self):
        canon = self._sample_canonicalizer()
        assert canon.canonicalize_tokens(["กล่อง", "พลาสติก"]) == ["กล่อง", "พลาสติก"]
        assert canon.canonicalize_tokens(["ไฟฉาย"]) == ["ไฟฉาย"]

    def test_respects_token_boundaries_without_midword_corruption(self):
        canon = self._sample_canonicalizer()
        # "เลส" inside another single token should NOT be replaced blindly
        tokens = tokenize_thai("สแตนเลส")
        assert canon.canonicalize_tokens(tokens) == ["สแตนเลส"]

    def test_expand_query_terms_returns_verified_siblings(self):
        canon = self._sample_canonicalizer()
        expanded = canon.expand_query_terms("เลส")
        assert expanded[0] == "เลส"
        assert "สแตนเลส" in expanded
        assert "stainless" in expanded
        assert "พลาสติก" not in expanded
