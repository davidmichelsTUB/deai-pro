"""The copies of pipeline states that the prefix cache keeps, at most max_copies of them

When the store is full, a new copy pushes out the deepest copy that no pipeline resumed from yet (of equally deep
copies the older one): the deeper a copy, the more it is specific to the pipeline that took it. Once every copy was
used, the least recently used one goes."""

from dataclasses import dataclass

from optimizer.prefix_cache.state import StateCopy


@dataclass
class StoredCopy:
    """A copy in the store, with what the store needs to know to choose which copy to drop"""
    state: StateCopy
    pipeline: str  # the pipeline that took the copy
    depth: int  # how many statements of the prefix the copy covers
    last_use: int  # the store's clock when the copy was added or last resumed from
    times_used: int = 0  # how many pipelines resumed from the copy


class CopyStore:
    """Copies of pipeline states by the id of the prefix they cover"""

    def __init__(self, max_copies: int):
        self.max_copies = max_copies
        self.copies: dict[str, StoredCopy] = {}  # prefix id -> copy
        self.clock = 0  # ticks on every addition and use, to tell which copy was used least recently

    def __contains__(self, prefix_id: str | None) -> bool:
        """Whether the store has a copy of the prefix"""
        return prefix_id in self.copies

    def add(self, prefix_id: str, state: StateCopy, pipeline: str, depth: int) -> None:
        """Keep a copy of the state after a prefix; if the store is full, first drop a copy to make room"""
        if len(self.copies) >= self.max_copies:
            del self.copies[self.copy_to_drop()]
        self.copies[prefix_id] = StoredCopy(state, pipeline, depth, last_use=self._tick())

    def use(self, prefix_id: str) -> StoredCopy:
        """The copy of a prefix, which counts as used from now on"""
        stored = self.copies[prefix_id]
        stored.times_used += 1
        stored.last_use = self._tick()
        return stored

    def copy_to_drop(self) -> str:
        """The prefix id of the copy to drop: the deepest copy that no pipeline resumed from yet, or the least
        recently used copy if every copy was used"""
        unused = [prefix_id for prefix_id, stored in self.copies.items() if stored.times_used == 0]
        if unused:
            return max(unused, key=self._depth_then_age)
        return min(self.copies, key=self._last_use)

    def _depth_then_age(self, prefix_id: str) -> tuple[int, int]:
        """Ranks a copy higher the deeper it is and, among equally deep copies, the longer ago it was used"""
        stored = self.copies[prefix_id]
        return stored.depth, -stored.last_use

    def _last_use(self, prefix_id: str) -> int:
        """When a copy was last used, on the store's clock"""
        return self.copies[prefix_id].last_use

    def _tick(self) -> int:
        """Advance the clock and return the new time"""
        self.clock += 1
        return self.clock
