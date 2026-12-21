"""Share one best relaxed structure between LBH workers using local RAM.

All read-modify-write operations use the same short lock. No random generation,
optimisation, console output or progress polling occurs under this lock.
Worker IDs are zero-based internally and printed as W1, W2, ... in the sandbox.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .config import CooperationConfig


@dataclass(frozen=True)
class Adoption:
    """A private copy of the exact team minimum when the claim succeeded."""

    generation: int
    donor: int
    energy: float
    coords: np.ndarray
    remaining: int


class BaseCamp:
    """One shared record, one counter per walker and a limited adoption quota.

    Construct once in the parent and pass to children at process creation.
    The minimum and the generation anchor are separate. Every lower energy
    updates the former, even if it is only a numerical refinement.
    """

    def __init__(self, context, policy: CooperationConfig, n_atoms: int):
        """Allocate shared storage with the same spawn context as the workers."""
        self.policy = policy
        self.n_atoms = n_atoms
        self._lock = context.Lock()
        self._xyz = context.RawArray("d", 3 * n_atoms)
        self._best = context.RawValue("d", float("inf"))
        self._anchor = context.RawValue("d", float("inf"))
        self._donor = context.RawValue("i", -1)
        self._iteration = context.RawValue("q", -1)
        self._generation = context.RawValue("q", 0)
        self._remaining = context.RawValue("i", 0)
        self._expirations = context.RawArray("q", policy.workers)
        # A generation tag avoids clearing a worker list on every improvement.
        self._last_claim = context.RawArray("q", policy.workers)
        self._waiting = context.RawValue(
            "i", policy.workers if policy.warmup_episodes else 0
        )

    def _view(self):
        """View the shared buffer while holding the lock. Never hand this view to LBH."""
        return np.frombuffer(self._xyz, dtype=np.float64).reshape(self.n_atoms, 3)

    def publish(self, worker, iteration, energy, coords):
        """Submit a local record and return its new generation number, or None.

        Small refinements update the exact structure and its supplier without
        granting extra claims. A qualifying record discards all unused slots.
        """
        if not 0 <= worker < self.policy.workers:
            raise ValueError("Invalid worker ID")
        if not np.isfinite(energy) or coords.shape != (self.n_atoms, 3):
            raise ValueError("Invalid record")
        with self._lock:
            if energy >= self._best.value:
                return None
            self._view()[:] = coords
            self._best.value = energy
            self._donor.value = worker
            self._iteration.value = iteration
            if self._anchor.value - energy < self.policy.min_global_improvement:
                return None
            self._anchor.value = energy
            self._generation.value += 1
            self._remaining.value = self.policy.quota
            return self._generation.value

    def expire(self, worker, *, restarting=True):
        """Register one patience expiration and atomically decide the next start.

        Return (adoption or None, opened_now). The last worker to finish warmup
        can claim immediately. A terminal expiration counts toward warmup but
        never spends a slot. Ineligible arrivals leave the quota untouched.
        """
        if not 0 <= worker < self.policy.workers:
            raise ValueError("Invalid worker ID")
        with self._lock:
            self._expirations[worker] += 1
            opened = False
            if self._expirations[worker] == self.policy.warmup_episodes:
                self._waiting.value -= 1
                opened = self._waiting.value == 0
            gen = self._generation.value
            if (
                not restarting
                or self._waiting.value
                or not self._remaining.value
                or self._last_claim[worker] == gen
                or (not self.policy.allow_self_adoption and worker == self._donor.value)
            ):
                return None, opened
            coords = self._view().copy()
            self._last_claim[worker] = gen
            self._remaining.value -= 1
            return Adoption(
                gen, self._donor.value, self._best.value, coords, self._remaining.value
            ), opened

    def snapshot(self):
        """Copy the team record and restart counts for end-of-run reporting."""
        with self._lock:
            return dict(
                best_energy=self._best.value,
                best_coords=self._view().copy(),
                worker=self._donor.value,
                iteration=self._iteration.value,
                generation=self._generation.value,
                remaining=self._remaining.value,
                warmup_complete=self._waiting.value == 0,
                expirations=tuple(self._expirations),
            )


class WorkerLink:
    """Worker-local interface to base camp, retaining only small event records."""

    def __init__(self, camp, worker, verbose=False):
        """Bind a unique worker ID to this walker's private event list."""
        self.camp = camp
        self.worker = worker
        self.verbose = verbose
        self.adoptions = []
        self.first_discovery = None

    def report(self, iteration, energy, coords, target_limit):
        """Report a home-grown minimum. A copied target never counts as a discovery."""
        if (
            target_limit is not None
            and energy <= target_limit
            and self.first_discovery is None
        ):
            self.first_discovery = dict(
                worker=self.worker,
                iteration=iteration,
                energy=energy,
                timestamp=perf_counter(),
            )
        self.camp.publish(self.worker, iteration, energy, coords)

    def restart(self, iteration, *, restarting=True):
        """Ask for an adoption once at expiry, logging the donor and remaining quota."""
        claim, opened = self.camp.expire(self.worker, restarting=restarting)
        if self.verbose and opened:
            print("Base camp | every worker has completed warmup", flush=True)
        if claim is not None:
            self.adoptions.append(
                dict(
                    iteration=iteration,
                    generation=claim.generation,
                    donor=claim.donor,
                    energy=claim.energy,
                )
            )
            if self.verbose:
                print(
                    f"W{self.worker + 1} | it {iteration:,} | adopted G{claim.generation} "
                    f"from W{claim.donor + 1} | E={claim.energy:.9f} | "
                    f"{claim.remaining} slots left",
                    flush=True,
                )
        return claim
