"""Certified dimension reduction for spectral risk measures of max-affine exposures.

Reference implementation accompanying the paper of the same title.
"""
from .spectral import (weights, rho, spectrum, iota, lp_norm,
                       effective_tail_support, tail_count, tail_split, tail_fraction,
                       tvar, dual_power,
                       proportional_hazard, wang, FAMILIES)
from .certificate import (Candidate, Projection, bracket, robust_bracket,
                          tight_envelope, certified_band, screen, guard)
from .cost import surrogate_cost, saving_factor, speedup_pass
from .cells import (CellTier, CellMeanTier, box_partition, rho_atoms,
                    vertex_memory_gb)
from . import screening
from .provenance import assert_version, git_commit, git_dirty, dump

__version__ = "1.6.0"
