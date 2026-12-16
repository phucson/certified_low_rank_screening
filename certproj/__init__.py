"""Certified dimension reduction for spectral risk measures of max-affine exposures.

Reference implementation accompanying the paper of the same title.
"""
from .spectral import (weights, rho, spectrum, iota, lp_norm,
                       effective_tail_support, tail_count, tvar, dual_power,
                       proportional_hazard, wang, FAMILIES)
from .certificate import (Candidate, Projection, bracket, robust_bracket,
                          tight_envelope, certified_band, screen)
from .cost import surrogate_cost, saving_factor, speedup_pass
from .cells import CellTier, box_partition, rho_atoms, vertex_memory_gb
from .provenance import assert_version, git_commit, git_dirty, dump

__version__ = "1.3.0"
