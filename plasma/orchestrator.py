"""Plasma: transactional integration of tier placement and residency.

This planner reserves logical resources; it does not allocate actual device memory.
"""
from dataclasses import dataclass
from .placement import Limits, Placement, Weight, plan
from .residency import ResidencyLedger


@dataclass(frozen=True)
class Admission:
    placement: Placement
    ledger: ResidencyLedger


def admit(weights: list[Weight], limits: Limits) -> Admission:
    """Produce a placement and reserve every host/device weight atomically."""
    placement = plan(weights, limits)
    ledger = ResidencyLedger(limits.gpu_bytes, limits.ram_bytes,
                             limits.gpu_reserved_bytes, limits.ram_reserved_bytes)
    sizes = {w.key: w.bytes for w in weights}
    for tier, keys in (("gpu", placement.gpu), ("ram", placement.ram)):
        for key in keys:
            if not ledger.reserve(key, tier, sizes[key]):
                raise AssertionError("placement exceeded ledger capacity")
    ledger.check()
    return Admission(placement, ledger)


def complete_reservations(admission: Admission) -> None:
    """Mark reservations complete ONLY after external transfers succeed."""
    for item in admission.ledger.snapshot():
        if item.state == "reserved":
            admission.ledger.complete(item.key)
    admission.ledger.check()
