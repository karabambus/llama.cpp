#!/usr/bin/env python3
"""Exhaustive credit-accounting model for the uberkernel's log-depth tree release.

Mirrors, in Python, the exact integer arithmetic that
`uber_barrier_global()` in ggml/src/ggml-et/et-kernels/src/uberkernel.c performs,
and asserts the two properties a deadlock/corruption depends on:

  1. every shire in `shire_mask` is credited EXACTLY ONCE per barrier
     (under-credit hangs; double-credit leaves a stray credit that the NEXT
     barrier consumes early),
  2. no shire OUTSIDE `shire_mask` is ever credited (a stray credit persists in
     that shire's FCC_1 counter and is consumed by whatever kernel — possibly
     another team's — runs there next).

Sysemu only ever launches a single shire, so it cannot exercise any of this;
this file is the actual coverage for the rank/child arithmetic.
"""

import itertools
import random

FANOUT = 4  # keep in sync with UBER_TREE_FANOUT in uberkernel.c


def ctz(x):
    """manual_ctzll"""
    if x == 0:
        return 64
    c = 0
    while (x & 1) == 0:
        x >>= 1
        c += 1
    return c


def popcount(x):
    """manual_popcountll"""
    c = 0
    while x:
        c += x & 1
        x >>= 1
    return c


def root_shire(shire_mask):
    """What the last-arriving elected hart credits: rank 0 == lowest set bit."""
    return ctz(shire_mask)


def children_of(shire_mask, shire_id, fanout=FANOUT):
    """What the designated forwarder of `shire_id` credits.

    Byte-for-byte the C: rank via popcount of the masked-off low bits, then
    `m &= m - 1` used both to skip the first `first_child` set bits and to walk
    the children. `m` running dry is what bounds rank < num_active_shires.
    """
    n = popcount(shire_mask)
    rank = popcount(shire_mask & ((1 << shire_id) - 1))
    first_child = fanout * rank + 1
    if first_child >= n:
        return []
    m = shire_mask
    for _ in range(first_child):
        m &= m - 1
    out = []
    k = 0
    while k < fanout and m:
        out.append(ctz(m))
        m &= m - 1
        k += 1
    return out


def check_mask(shire_mask, fanout=FANOUT):
    active = [s for s in range(64) if (shire_mask >> s) & 1]
    n = len(active)
    assert n >= 1

    credits = {}

    def credit(sid, who):
        assert (shire_mask >> sid) & 1, (
            f"STRAY CREDIT to inactive shire {sid} from {who}, mask={shire_mask:#x}")
        credits[sid] = credits.get(sid, 0) + 1

    # The last elected hart to arrive credits rank 0 only.
    credit(root_shire(shire_mask), "root release")

    # Then the tree drains: a shire forwards only once it has itself been
    # credited, so process in release order and assert nobody forwards early.
    released = set()
    queue = [root_shire(shire_mask)]
    depth_of = {root_shire(shire_mask): 0}
    while queue:
        sid = queue.pop(0)
        assert sid not in released, f"shire {sid} released twice"
        released.add(sid)
        for c in children_of(shire_mask, sid, fanout):
            credit(c, f"forwarder in shire {sid}")
            depth_of[c] = depth_of[sid] + 1
            queue.append(c)

    for sid in active:
        got = credits.get(sid, 0)
        assert got == 1, (
            f"shire {sid} got {got} credits (want exactly 1), mask={shire_mask:#x}")
    assert set(credits) == set(active), "credited set != active set"
    assert released == set(active), (
        f"HANG: shires never released: {sorted(set(active) - released)}, mask={shire_mask:#x}")

    return max(depth_of.values()), max(
        len(children_of(shire_mask, s, fanout)) for s in active)


def main():
    rng = random.Random(20260726)
    checked = 0
    depths = {}

    # (a) every contiguous mask 1..64 shires, i.e. num_active_shires 1..64,
    #     which covers the required 1..33 and every n that is not a power of K.
    for n in range(1, 65):
        d, _ = check_mask((1 << n) - 1)
        depths[n] = d
        checked += 1

    # (b) the real launch masks and the master-shire-adjacent ones.
    for mask in (0xFFFFFFFF, 0x1, 0x3, 0x100000000, 0x1FFFFFFFF, 0xFFFFFFFE,
                 0xAAAAAAAA, 0x55555555, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF):
        check_mask(mask)
        checked += 1

    # (c) exhaustive over every subset of an 8-shire chip (all 255 masks) --
    #     catches sparse/holey masks the contiguous sweep cannot.
    for bits in range(1, 256):
        check_mask(bits)
        checked += 1

    # (d) exhaustive over every mask with popcount<=3 anywhere in 64 shires,
    #     where the rank->shire mapping is most easily fooled by high bits.
    for k in (1, 2, 3):
        for combo in itertools.combinations(range(64), k):
            check_mask(sum(1 << b for b in combo))
            checked += 1

    # (e) random sparse masks over the full 64-shire space.
    for _ in range(4000):
        mask = rng.getrandbits(64)
        if mask == 0:
            continue
        check_mask(mask)
        checked += 1

    # (f) same properties for other fan-outs, so retuning UBER_TREE_FANOUT is safe.
    for f in (2, 3, 4, 5, 8, 16, 64):
        for n in range(1, 65):
            check_mask((1 << n) - 1, f)
            checked += 1
        for _ in range(400):
            mask = rng.getrandbits(64)
            if mask:
                check_mask(mask, f)
                checked += 1

    print(f"OK: {checked} masks checked, all exactly-once, zero stray credits.")
    print(f"    fanout K={FANOUT} tree depth: "
          + ", ".join(f"n={n}:{depths[n]}" for n in (1, 2, 4, 5, 8, 16, 21, 32, 33, 64)))
    print(f"    n=32: depth {depths[32]}, "
          f"critical-path fcc_send stores = 2*(1+{depths[32]}) = {2 * (1 + depths[32])}"
          f"  (serial release: 64)")


if __name__ == "__main__":
    main()
