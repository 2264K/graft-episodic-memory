# -*- coding: utf-8 -*-
"""
Entity-sampling helpers used by e2_6b_natural_span.py and
e2_5c_score_key_selector.py.

Trimmed for release: the original development version of this module also
contained a full templated multi-relation training harness (NatEpisodeMaker,
held-out template/relation splits) that was built on top of earlier
prototype scripts not included in this release. Only the entity-sampling
utilities that the released scripts actually import are kept here:
REAL_ENTITIES and sample_entity() (which depends on make_entity()).
"""
import random  # noqa: F401  (kept for parity with call sites that pass a random.Random instance)


REAL_ENTITIES = [  # fixed real-world entity pool, for entity-distribution generalization
    "France", "England", "Japan", "Italy", "Germany", "Spain", "Russia", "China", "Canada", "Egypt",
    "Brazil", "Mexico", "Korea", "India", "Turkey", "Greece", "Poland", "Sweden", "Norway", "Kenya",
    "Alice", "Robert", "Maria", "David", "Sarah", "Michael", "Emma", "James", "Olivia", "Daniel",
    "Henry", "Lucy", "Thomas", "Anna", "Peter", "Julia", "Martin", "Laura", "Simon", "Clara",
    "Boston", "Berlin", "Madrid", "Sydney", "Toronto", "Chicago", "Vienna", "Dublin", "Oslo", "Lisbon",
]


def make_entity(rng):
    """Synthetic procedurally-generated entity name (zq + 5 letters + 4 digits)."""
    letters = "abcdefghijkmnopqrstuvwxyz"
    stem = "".join(rng.choice(letters) for _ in range(5))
    return f"zq{stem}{rng.randrange(1000, 9999)}"


def sample_entity(rng):
    """Entity sampler: 50% fixed real-world entities, 50% synthetic procedural entities."""
    return rng.choice(REAL_ENTITIES) if rng.random() < 0.5 else make_entity(rng)
