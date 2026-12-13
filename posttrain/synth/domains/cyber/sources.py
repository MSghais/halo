"""The pinned cyber catalogs and the seed builder each one feeds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from posttrain.synth.domains.cyber.attack import ATTACK_TASKS, build_attack_seeds
from posttrain.synth.domains.cyber.controls import CONTROL_TASKS, build_control_seeds
from posttrain.websearch.catalogs import PinnedCatalog

ATTACK_ENTERPRISE = PinnedCatalog(
    name="mitre-attack-enterprise-20.1",
    page_url="https://attack.mitre.org/",
    data_url=(
        "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
        "a8db2f52eb933c9c99060c123e088b3326d3a607/enterprise-attack/enterprise-attack-20.1.json"
    ),
)
NIST_SP800_53 = PinnedCatalog(
    name="nist-sp800-53-rev5.2.0",
    page_url="https://csrc.nist.gov/pubs/sp/800/53/r5/upd1/final",
    data_url=(
        "https://raw.githubusercontent.com/usnistgov/oscal-content/"
        "5006f18c8047643eaa70e35dd0d20a58bcc41856/nist.gov/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json"
    ),
)

# Taxonomy ``catalog`` value -> the pinned file, its seed builder and its task kinds.
CATALOG_SOURCES: dict[str, tuple[PinnedCatalog, Callable[..., list[dict[str, Any]]], Sequence[str]]] = {
    "attack": (ATTACK_ENTERPRISE, build_attack_seeds, ATTACK_TASKS),
    "controls": (NIST_SP800_53, build_control_seeds, CONTROL_TASKS),
}
