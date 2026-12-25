import heapq
import os


def prune_subsets(raw_masks):
    """Drop empty, repeated and contained subsets, largest first."""
    ordered = sorted(set(raw_masks) - {0}, key=int.bit_count, reverse=True)
    kept = []
    for mask in ordered:
        if all(mask & other != mask for other in kept):
            kept.append(mask)
    return tuple(kept)


class ExactCover:
    """Iterative-deepening exact set cover for a single instance."""

    def __init__(self, width, raw_masks):
        self.width = width
        self.full = (1 << width) - 1
        self.masks = prune_subsets(raw_masks)
        self.dead = {}

        self.options = [[] for _ in range(width)]
        self.conflict = [0] * width
        for mask in self.masks:
            bits = mask
            while bits:
                bit = bits & -bits
                element = bit.bit_length() - 1
                self.options[element].append(mask)
                self.conflict[element] |= mask
                bits -= bit
        self.options = tuple(tuple(group) for group in self.options)

        # Packings and branching both start from the element offered
        # by the fewest subsets.
        self.packing_walk = tuple(
            (1 << e, self.conflict[e])
            for e in sorted(
                range(width), key=lambda e: (len(self.options[e]), e)
            )
        )
        self.branch_walk = tuple(
            sorted(range(width), key=lambda e: len(self.options[e]))
        )
        self.prefix = [0]
        for size in sorted((m.bit_count() for m in self.masks), reverse=True):
            self.prefix.append(self.prefix[-1] + size)

    def packing_bound(self, uncovered):
        bound = 0
        rest = uncovered
        for bit, conflict in self.packing_walk:
            if rest & bit:
                bound += 1
                rest &= ~conflict
                if not rest:
                    break
        return bound

    def greedy_size(self):
        uncovered = self.full
        count = 0
        while uncovered:
            winner = max(self.masks, key=lambda m: (m & uncovered).bit_count())
            uncovered &= ~winner
            count += 1
        return count

    def reachable(self, uncovered, budget):
        if not uncovered:
            return True
        if budget == 0 or self.dead.get(uncovered, -1) >= budget:
            return False
        needed = uncovered.bit_count()
        if (
            self.prefix[budget] < needed
            or self.packing_bound(uncovered) > budget
            or sum(
                heapq.nlargest(
                    budget,
                    ((mask & uncovered).bit_count() for mask in self.masks),
                )
            )
            < needed
        ):
            self.dead[uncovered] = budget
            return False

        element = next(e for e in self.branch_walk if uncovered >> e & 1)
        if budget == 1:
            possible = any(
                mask & uncovered == uncovered for mask in self.options[element]
            )
            if not possible:
                self.dead[uncovered] = budget
            return possible

        fresh_parts = sorted(
            (mask & uncovered for mask in self.options[element]),
            key=int.bit_count,
            reverse=True,
        )
        attempted = []
        for part in fresh_parts:
            if any(part & earlier == part for earlier in attempted):
                continue
            attempted.append(part)
            if self.reachable(uncovered & ~part, budget - 1):
                return True
        self.dead[uncovered] = budget
        return False

    def answer(self):
        if self.masks[0] == self.full:
            return 1
        upper = self.greedy_size()
        lower = self.packing_bound(self.full)
        while self.prefix[lower] < self.width:
            lower += 1
        for budget in range(lower, upper):
            if self.reachable(self.full, budget):
                return budget
        return upper


def solve_instance(width, masks):
    union = 0
    for mask in masks:
        union |= mask
    if union != (1 << width) - 1:
        return -1
    return ExactCover(width, masks).answer()


def parse_batch(data):
    values = list(map(int, data.split()))
    cursor = 1
    batch = []
    for _ in range(values[0]):
        width, subset_count = values[cursor], values[cursor + 1]
        cursor += 2
        masks = []
        for _ in range(subset_count):
            size = values[cursor]
            cursor += 1
            mask = 0
            for element in values[cursor : cursor + size]:
                mask |= 1 << element
            cursor += size
            masks.append(mask)
        batch.append((width, masks))
    return batch


def main():
    source_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    target_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    filename = next(name for name in os.listdir(source_dir) if name.endswith(".in"))
    with open(os.path.join(source_dir, filename), "rb") as source:
        batch = parse_batch(source.read())
    lines = [str(solve_instance(width, masks)) for width, masks in batch]
    destination = os.path.join(target_dir, filename.removesuffix(".in") + ".out")
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(descriptor, ("\n".join(lines) + "\n").encode())
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    main()
