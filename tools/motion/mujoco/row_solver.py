"""MuJoCo's constraint problem solved among its rows, for MuJoCo Warp's step (`RowSolver.step2`, in
place of `mjw.step2`): the same answer as MJWarp's own Newton solver, for much less work where a
world has few rows and many joints, as the practice's pairs have (about 13 rows that matter, 70
joints' motions).

MuJoCo asks for the accelerations x that make 1/2 (x - x0)' M (x - x0) + s(J x - aref) least, x0
the accelerations with no constraint and s each row's cost (a foot on the floor, a joint at its end,
friction in a joint). Its Newton solver, MJWarp's too, takes each step in x: a matrix of 70 by 70
made and factored each round. But every x it can end at is x0 + M^-1 J' l, a force l for each row, so
the step can be taken in l. With A = J M^-1 J' (made once a step) and W = B B' the rows' stiffness
where they stand, Newton's step in x is, by the push-through identity,

    dl = -r - B y,   (I + B' A B) y = -B' A r,   r = l - f(J x - aref),

a matrix as large as the rows that are stiff there, about 9 by 9. The cost is strictly convex, so
both roads end at the one answer (checked against MuJoCo's own, `test_row_solver.py`).

What makes it small for our fighters: they move in a plane, so the rows of a contact that point out
of it, or turn about its axes, have no entry in J and no pull, and are left out; and M falls apart
into one block a fighter, whose factor L' D L (Featherstone 2005, as MuJoCo's own) fills in nothing,
so a row touches only its bones' chain of joints down to the hips.

Seven launches a step, blocks of 32 threads (256 for a crowded world), no waiting on the slowest world: each does its own
rounds inside one block (MJWarp launches every kernel of a round for all worlds until the last one is
done):
- `_factor_kernel`: M's factor and x0, a block a fighter;
- `_rows_kernel`: which rows count, and for each its J x0 - aref and its part of A's root, a block a
  world;
- `_newton_kernel`: A and the rounds in shared memory, a block a world, for few rows, and again for the
  rare worlds with many (fighters on the floor) and very many (in a heap);
- `_accelerations_kernel`: x from the forces, a block a fighter;
- the implicit step's own matrix, by `_factor_kernel` again.

MJWarp (Apache-2.0) makes everything around it: where the bodies are, the contacts, the rows, the
muscles' pull and the step's end."""

from __future__ import annotations

from typing import Any

import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src import derivative, forward
from mujoco_warp._src.warp_util import side_stream

wp.set_module_options({"enable_backward": False, "max_unroll": 4})

# The threads that go in step on the card, which a block is made of; a common world's block is one of
# them, and a crowded world's several, since the batch waits for the last of those.
WARP = 32
LANES, LANES_CROWD = WARP, 8 * WARP
FRICTION, ONE_SIDED, CONE, TANGENT = 0, 1, 2, 3
# MuJoCo's constraint types (mjtConstraint).
FRICTION_DOF, FRICTION_TENDON, ELLIPTIC = 1, 2, 7
# A contact's rows at most: its push, two slides, a spin and two rolls.
WIDE = 6
# And of those that count, in a plane, at most, as good as always: the push, a slide and a roll.
NARROW = 3
FAR = 1.0e30


# -- what Warp has no word for: a shared tile's element set without the barrier its own assignment
# ends with (both as MJWarp's own kernels do), and a warp's sums ----------------------------------------

@wp.func_native(snippet="WP_TILE_SYNC();")
def _sync(): ...


@wp.func_native(snippet="t.data(wp::tile_coord(i)) = v;")
def _set(t: Any, i: int, v: float): ...


@wp.func_native(snippet="t.data(wp::tile_coord(i)) = v;")
def _seti(t: Any, i: int, v: int): ...


@wp.func_native(snippet="""
#if defined(__CUDA_ARCH__)
    for (int o = 16; o > 0; o >>= 1) {
        x.c[0] += __shfl_xor_sync(0xffffffffu, x.c[0], o);
        x.c[1] += __shfl_xor_sync(0xffffffffu, x.c[1], o);
        x.c[2] += __shfl_xor_sync(0xffffffffu, x.c[2], o);
    }
#endif
    return x;
""")
def _warp_sums(x: wp.vec3) -> wp.vec3: ...


@wp.func_native(snippet="""
#if defined(__CUDA_ARCH__)
    int y = x;
    int me = threadIdx.x & 31;
    for (int o = 1; o < 32; o <<= 1) {
        int z = __shfl_up_sync(0xffffffffu, y, o);
        if (me >= o) y += z;
    }
    return wp::vec2i(y - x, __shfl_sync(0xffffffffu, y, 31));
#else
    return wp::vec2i(0, x);
#endif
""")
def _warp_before(x: int) -> wp.vec2i: ...


@wp.func
def _sums(x: wp.vec3, notes: Any, lane: int) -> wp.vec3:
    """The sums of `x` over the block: each warp's by its own means, theirs over `notes`."""
    of = _warp_sums(x)
    if wp.block_dim() <= WARP:
        return of
    if lane % WARP == 0:
        for i in range(3):
            _set(notes, 3 * (lane // WARP) + i, of[i])
    _sync()
    total = wp.vec3()
    for q in range(wp.block_dim() // WARP):
        total += wp.vec3(notes[3 * q], notes[3 * q + 1], notes[3 * q + 2])
    _sync()
    return total


@wp.func
def _before(x: int, notes: Any, lane: int) -> wp.vec2i:
    """The sum of `x` over the lanes before this one, and over all of them."""
    of = _warp_before(x)
    if wp.block_dim() <= WARP:
        return of
    if lane % WARP == 0:
        _set(notes, lane // WARP, float(of[1]))
    _sync()
    before, every = int(of[0]), int(0)
    for q in range(wp.block_dim() // WARP):
        here = int(notes[q])
        every += here
        if q < lane // WARP:
            before += here
    _sync()
    return wp.vec2i(before, every)


@wp.func
def _at(i: int, j: int) -> int:
    """Where entry (i, j) of a symmetric matrix lies in its packed lower triangle."""
    hi = wp.max(i, j)
    return hi * (hi + 1) // 2 + wp.min(i, j)


# -- M's factor -----------------------------------------------------------------------------------

@wp.func
def _outward(t: int, levels: int, steps_at: wp.array2d(dtype=int), steps: wp.array(dtype=int), L: Any, x: Any, lane: int):
    """x = L^-1 x, from the hips out: all the joints as far from them as each other at once."""
    for level in range(levels):
        for e in range(steps_at[t, level] + lane, steps_at[t, level + 1], wp.block_dim()):
            op = steps[e]
            to = (op >> 8) & 255
            _set(x, to, x[to] - L[op >> 16] * x[op & 255])
        _sync()


def _factor_kernel(entries: int, dofs: int, levels: int, store: bool):
    """M = L' D L of one fighter and x = M^-1 rhs, by its lanes together, from the ends of its limbs
    to its hips and back. L's rows are M's, with 1/D in each one's last place."""

    @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True})
    def factor(
        dofadr: wp.array(dtype=int), dofnum: wp.array(dtype=int), rownnz: wp.array(dtype=int),
        rowadr: wp.array(dtype=int), near: wp.array(dtype=int), row_of: wp.array(dtype=int),
        takes_at: wp.array(dtype=int), takes: wp.array(dtype=int), steps_at: wp.array2d(dtype=int),
        steps: wp.array(dtype=int), M: wp.array2d(dtype=float), rhs: wp.array2d(dtype=float),
        L_out: wp.array2d(dtype=float), x_out: wp.array2d(dtype=float),
    ):
        w, t, lane = wp.tid()
        lanes = wp.block_dim()
        d0, nd = int(dofadr[t]), int(dofnum[t])
        base = int(rowadr[d0])
        last = d0 + nd - 1
        nc = rowadr[last] + rownnz[last] - base
        L = wp.tile_empty(shape=(entries,), dtype=float, storage="shared")
        x = wp.tile_empty(shape=(dofs,), dtype=float, storage="shared")
        inverse = wp.tile_empty(shape=(dofs,), dtype=float, storage="shared")
        for e in range(lane, nc, lanes):
            _set(L, e, M[w, base + e])
        for i in range(lane, nd, lanes):
            _set(x, i, rhs[w, d0 + i])
        _sync()
        for back in range(nd):
            k = nd - 1 - back
            row = int(rowadr[d0 + k])
            at = row - base
            z = rownnz[d0 + k] - 1
            over = 1.0 / L[at + z]
            xk = x[k] * over
            start = int(takes_at[d0 + k])
            for e in range(lane, z * (z + 1) // 2, lanes):
                op = takes[start + e]
                to = op >> 10
                _set(L, to, L[to] - L[at + ((op >> 5) & 31)] * L[at + (op & 31)] * over)
            for p in range(lane, z, lanes):
                c = near[row + p]
                _set(x, c, x[c] - L[at + p] * xk)
            _sync()
        for i in range(lane, nd, lanes):
            _set(inverse, i, 1.0 / L[rowadr[d0 + i] - base + rownnz[d0 + i] - 1])
        _sync()
        for i in range(lane, nd, lanes):
            _set(x, i, x[i] * inverse[i])
        for e in range(lane, nc, lanes):
            # (A row's last place is its own joint's, marked by its sign.)
            r = row_of[base + e]
            if r < 0:
                _set(L, e, inverse[-r - 1])
            else:
                _set(L, e, L[e] * inverse[r])
        _sync()
        _outward(t, wp.static(levels), steps_at, steps, L, x, lane)
        for i in range(lane, nd, lanes):
            x_out[w, d0 + i] = x[i]
        if wp.static(store):
            for e in range(lane, nc, lanes):
                L_out[w, base + e] = L[e]

    return factor


def _accelerations_kernel(entries: int, dofs: int, levels: int):
    """x = x0 + M^-1 J' l of one fighter, from `qfrc` = J' l, and M x."""

    @wp.kernel(module="unique", enable_backward=False, module_options={"fast_math": True})
    def accelerations(
        dofadr: wp.array(dtype=int), dofnum: wp.array(dtype=int), rownnz: wp.array(dtype=int),
        rowadr: wp.array(dtype=int), near: wp.array(dtype=int), steps_at: wp.array2d(dtype=int),
        steps: wp.array(dtype=int), L_in: wp.array2d(dtype=float), x0: wp.array2d(dtype=float),
        qfrc: wp.array2d(dtype=float), smooth: wp.array2d(dtype=float), x_out: wp.array2d(dtype=float),
        Mx_out: wp.array2d(dtype=float),
    ):
        w, t, lane = wp.tid()
        lanes = wp.block_dim()
        d0, nd = int(dofadr[t]), int(dofnum[t])
        base = int(rowadr[d0])
        last = d0 + nd - 1
        nc = rowadr[last] + rownnz[last] - base
        L = wp.tile_empty(shape=(entries,), dtype=float, storage="shared")
        x = wp.tile_empty(shape=(dofs,), dtype=float, storage="shared")
        for e in range(lane, nc, lanes):
            _set(L, e, L_in[w, base + e])
        for i in range(lane, nd, lanes):
            _set(x, i, qfrc[w, d0 + i])
        _sync()
        for back in range(nd):
            k = nd - 1 - back
            row = int(rowadr[d0 + k])
            xk = float(x[k])
            for p in range(lane, rownnz[d0 + k] - 1, lanes):
                c = near[row + p]
                _set(x, c, x[c] - L[row - base + p] * xk)
            _sync()
        for i in range(lane, nd, lanes):
            _set(x, i, x[i] * L[rowadr[d0 + i] - base + rownnz[d0 + i] - 1])
        _sync()
        _outward(t, wp.static(levels), steps_at, steps, L, x, lane)
        for i in range(lane, nd, lanes):
            dof = d0 + i
            x_out[w, dof] = x0[w, dof] + x[i]
            Mx_out[w, dof] = smooth[w, dof] + qfrc[w, dof]

    return accelerations


# -- the rows -------------------------------------------------------------------------------------

def _rows_kernel(chain: int, most: int, few: int, middle: int, room: int, every: bool):
    """Which of a world's rows count, in the order MJWarp wrote them (`pick`), where each contact's
    begin (`first`, `begins`), and for each: J x0 - aref (`free`), J x - aref at the last step's x
    (`warm`), and D^-1/2 L'^-1 J' along the joints of its chain in each fighter (`root`, `leaf`)."""
    links = wp.types.vector(length=chain, dtype=float)

    @wp.kernel(module="unique", enable_backward=False)
    def rows(
        second: int, rownnz: wp.array(dtype=int), rowadr: wp.array(dtype=int), colind: wp.array(dtype=int),
        nefc: wp.array(dtype=int), kind: wp.array2d(dtype=int), contact: wp.array2d(dtype=int),
        contact_row: wp.array2d(dtype=int), aref: wp.array2d(dtype=float), J_rownnz: wp.array2d(dtype=int),
        J_rowadr: wp.array2d(dtype=int), J_colind: wp.array3d(dtype=int), J: wp.array3d(dtype=float),
        L: wp.array2d(dtype=float), x0: wp.array2d(dtype=float), before: wp.array2d(dtype=float),
        root: wp.array3d(dtype=float), leaf: wp.array3d(dtype=int), free: wp.array2d(dtype=float),
        warm: wp.array2d(dtype=float), pick: wp.array2d(dtype=int), first: wp.array2d(dtype=int),
        begins: wp.array2d(dtype=int), count: wp.array(dtype=int), blocks: wp.array(dtype=int),
        many: wp.array2d(dtype=int), listed: wp.array(dtype=int), apart: wp.array(dtype=int),
        crowded: wp.array(dtype=int), busiest: wp.array(dtype=int),
    ):
        w, lane = wp.tid()
        lanes = wp.block_dim()
        n = wp.min(nefc[w], most)
        # Each row: 0 left out, 1 kept, 2 kept and the first of its contact, or alone.
        keeps = wp.tile_empty(shape=(most,), dtype=int, storage="shared")
        for r in range(lane, n, lanes):
            nnz, adr = int(J_rownnz[w, r]), int(J_rowadr[w, r])
            at_free, at_warm = -aref[w, r], -aref[w, r]
            leaf0, leaf1 = int(-1), int(-1)
            for e in range(nnz):
                c, value = int(J_colind[w, 0, adr + e]), float(J[w, 0, adr + e])
                if value != 0.0:
                    at_free += value * x0[w, c]
                    at_warm += value * before[w, c]
                    # (A chain's last joint has its highest number, in whichever order it is listed.)
                    if c < second:
                        leaf0 = wp.max(leaf0, c)
                    else:
                        leaf1 = wp.max(leaf1, c)
            heads = True
            if kind[w, r] == ELLIPTIC:
                heads = contact_row[contact[w, r], 0] == r
            keep = int(0)
            if heads:
                keep = 2
            elif leaf0 >= 0 or leaf1 >= 0 or wp.static(every):
                keep = 1
            _seti(keeps, r, keep)
            free[w, r] = at_free
            warm[w, r] = at_warm
            leaf[w, r, 0] = leaf0
            leaf[w, r, 1] = leaf1
            for side in range(2):
                end = int(leaf0)
                if side == 1:
                    end = int(leaf1)
                if end >= 0:
                    z, row = int(rownnz[end]), int(rowadr[end])
                    x = links()
                    for e in range(nnz):
                        c, value = int(J_colind[w, 0, adr + e]), float(J[w, 0, adr + e])
                        if value != 0.0 and (c >= second) == (side == 1):
                            # Its place in the chain: how many joints come before it.
                            x[rownnz[c] - 1] = value
                    for back in range(z):
                        p = z - 1 - back
                        k = int(rowadr[colind[row + p]])
                        xp = float(x[p])
                        for q in range(p):
                            x[q] = x[q] - L[w, k + q] * xp
                        root[w, r, side * chain + p] = xp * wp.sqrt(L[w, k + p])
        _sync()
        if lane == 0:
            i, b, widest = int(0), int(0), int(0)
            for r in range(n):
                keep = int(keeps[r])
                if keep != 0:
                    if keep == 2:
                        if i + WIDE > room:
                            crowded[w] = crowded[w] + 1
                            break
                        begins[w, b] = i
                        b += 1
                    pick[w, i] = r
                    first[w, i] = begins[w, b - 1]
                    i += 1
                    widest = wp.max(widest, i - begins[w, b - 1])
            begins[w, b] = i
            count[w] = i
            blocks[w] = b
            apart[w] = 0
            wp.atomic_max(busiest, 0, i)
            if i > few or widest > NARROW:
                apart[w] = 1
                size = int(0)
                if i > middle:
                    size = 1
                many[size, wp.atomic_add(listed, size, 1)] = w

    return rows


def _newton_kernel(cap: int, wide_most: int, size: int, chain: int, rounds: int, looks: int):
    """The rounds for the worlds with at most `cap` rows that count: the common ones (`size` -1), or those
    listed apart as crowded (0) or as heaps (1): each row's force (`force`, by MJWarp's rows) and their pull on the joints (`qfrc`,
    added up)."""
    packed, entries, ends = cap * (cap + 1) // 2, cap * wide_most, cap + 1

    @wp.kernel(module="unique", enable_backward=False)
    def newton(
        pairs: wp.array(dtype=int), common: wp.array2d(dtype=int), cone_share: wp.array(dtype=float),
        goal: float, slots: int, many: wp.array2d(dtype=int), listed: wp.array(dtype=int), apart: wp.array(dtype=int),
        count: wp.array(dtype=int), blocks: wp.array(dtype=int), pick: wp.array2d(dtype=int),
        first: wp.array2d(dtype=int), begins: wp.array2d(dtype=int), kind: wp.array2d(dtype=int),
        contact: wp.array2d(dtype=int), friction: wp.array(dtype=mjw._src.types.vec5), D_in: wp.array2d(dtype=float),
        loss_in: wp.array2d(dtype=float), leaf: wp.array3d(dtype=int), root: wp.array3d(dtype=float),
        free: wp.array2d(dtype=float), warm: wp.array2d(dtype=float), J_rownnz: wp.array2d(dtype=int),
        J_rowadr: wp.array2d(dtype=int), J_colind: wp.array3d(dtype=int), J: wp.array3d(dtype=float),
        force: wp.array2d(dtype=float), qfrc: wp.array2d(dtype=float), took: wp.array(dtype=int),
    ):
        block, lane = wp.tid()
        lanes = wp.block_dim()
        A = wp.tile_empty(shape=(packed,), dtype=float, storage="shared")
        S = wp.tile_empty(shape=(packed,), dtype=float, storage="shared")
        B = wp.tile_empty(shape=(entries,), dtype=float, storage="shared")
        D = wp.tile_empty(shape=(cap,), dtype=float, storage="shared")
        scale = wp.tile_empty(shape=(cap,), dtype=float, storage="shared")
        l = wp.tile_empty(shape=(cap,), dtype=float, storage="shared")
        at = wp.tile_empty(shape=(cap,), dtype=float, storage="shared")
        f = wp.tile_empty(shape=(cap,), dtype=float, storage="shared")
        v = wp.tile_empty(shape=(cap,), dtype=float, storage="shared")
        # (Two each: a slide's direction, then the small system's answer; its right side, then the step.)
        u = wp.tile_empty(shape=(cap,), dtype=float, storage="shared")
        y = wp.tile_empty(shape=(cap,), dtype=float, storage="shared")
        what = wp.tile_empty(shape=(cap,), dtype=int, storage="shared")
        begin = wp.tile_empty(shape=(ends,), dtype=int, storage="shared")
        # Each column's first row and how many it has; each contact's or lone row's first column and how many.
        col = wp.tile_empty(shape=(cap,), dtype=int, storage="shared")
        cols = wp.tile_empty(shape=(cap,), dtype=int, storage="shared")

        notes = wp.tile_empty(shape=(32,), dtype=float, storage="shared")

        # (One world a block; of the listed ones every `slots`th, however many there are.)
        until = block + 1
        if wp.static(size >= 0):
            until = int(listed[wp.static(size)])
        for entry in range(block, until, slots):
            w = int(entry)
            if wp.static(size >= 0):
                w = int(many[wp.static(size), entry])
            n, nb = int(count[w]), int(blocks[w])
            if wp.static(size < 0):
                if apart[w] != 0:
                    continue
            for i in range(lane, n, lanes):
                r = int(pick[w, i])
                k = int(kind[w, r])
                is_a = int(ONE_SIDED)
                s = float(0.0)
                if k == FRICTION_DOF or k == FRICTION_TENDON:
                    is_a = FRICTION
                    s = float(loss_in[w, r])
                elif k == ELLIPTIC:
                    place = r - pick[w, first[w, i]]
                    rub = friction[contact[w, r]]
                    if place == 0:
                        is_a = CONE
                        s = rub[0] * cone_share[w % cone_share.shape[0]]
                    else:
                        is_a = TANGENT
                        s = float(rub[place - 1])
                _seti(what, i, is_a)
                _set(scale, i, s)
                _set(D, i, D_in[w, r])
                _set(at, i, warm[w, r])
                _set(l, i, 0.0)
            for b in range(lane, nb + 1, lanes):
                _seti(begin, b, begins[w, b])
            for e in range(lane, n * (n + 1) // 2, lanes):
                pair = int(pairs[e])
                r, o = int(pick[w, pair >> 8]), int(pick[w, pair & 255])
                s = float(0.0)
                for side in range(2):
                    mine, other = int(leaf[w, r, side]), int(leaf[w, o, side])
                    if mine >= 0 and other >= 0:
                        for p in range(common[mine, other]):
                            s += root[w, r, side * chain + p] * root[w, o, side * chain + p]
                _set(A, e, s)
            _sync()

            turn = int(0)
            # (The first pass is Newton's step from the last step's accelerations, which are no x0 + M^-1 J' l:
            # there `at` is their J x - aref, and l, still 0, becomes the forces where the step ends.)
            for pass_ in range(rounds + 1):
                # Each contact's or lone row's force where it stands, and its stiffness's root, a column of
                # B for each way in which it is stiff.
                m = int(0)
                for b0 in range(0, nb, lanes):
                    b = b0 + lane
                    new, zone, i0, wide = int(0), int(0), int(0), int(0)
                    h, g, mu = float(0.0), float(0.0), float(0.0)
                    if b < nb:
                        i0 = int(begin[b])
                        wide = begin[b + 1] - i0
                        x, d = float(at[i0]), float(D[i0])
                        if what[i0] == FRICTION:
                            most = float(scale[i0])
                            push = -d * x
                            if wp.abs(push) <= most:
                                zone, new = 1, 1
                            _set(f, i0, wp.clamp(push, -most, most))
                        elif what[i0] == ONE_SIDED:
                            if x < 0.0:
                                zone, new = 1, 1
                            _set(f, i0, wp.max(-d * x, 0.0))
                        else:
                            mu = float(scale[i0])
                            N = mu * x
                            TT = float(0.0)
                            for p in range(1, wide):
                                slide = at[i0 + p] * scale[i0 + p]
                                TT += slide * slide
                            T = wp.sqrt(TT)
                            if N >= mu * T:
                                for p in range(wide):
                                    _set(f, i0 + p, 0.0)
                            elif mu * N + T <= 0.0:
                                zone, new = 1, wide
                                for p in range(wide):
                                    _set(f, i0 + p, -D[i0 + p] * at[i0 + p])
                            else:
                                zone = 2
                                stiff = d / (mu * mu * (1.0 + mu * mu))
                                short = N - mu * T
                                _set(f, i0, -stiff * short * mu)
                                for p in range(1, wide):
                                    way = at[i0 + p] * scale[i0 + p] / T
                                    _set(u, i0 + p, way)
                                    _set(f, i0 + p, stiff * short * mu * way * scale[i0 + p])
                                h = wp.sqrt(stiff)
                                g = h * wp.sqrt(wp.max(mu * mu - mu * N / T, 0.0))
                                new = 1
                                if wide == 3:
                                    new = 2
                                elif wide > 3:
                                    new = wide
                    placed = _before(new, notes, lane)
                    c = m + placed[0]
                    m += placed[1]
                    if b < nb:
                        _seti(cols, b, c | new << 8)
                        if zone == 1:
                            for p in range(new):
                                _seti(col, c + p, i0 + p | 1 << 8)
                                _set(B, (c + p) * wide_most, wp.sqrt(D[i0 + p]))
                        elif zone == 2:
                            _seti(col, c, i0 | wide << 8)
                            _set(B, c * wide_most, h * mu)
                            for p in range(1, wide):
                                _set(B, c * wide_most + p, -h * mu * u[i0 + p] * scale[i0 + p])
                            if wide == 3:
                                _seti(col, c + 1, i0 + 1 | 2 << 8)
                                _set(B, (c + 1) * wide_most, -g * u[i0 + 2] * scale[i0 + 1])
                                _set(B, (c + 1) * wide_most + 1, g * u[i0 + 1] * scale[i0 + 2])
                            elif wide > 3:
                                for q in range(1, wide):
                                    _seti(col, c + q, i0 + 1 | (wide - 1) << 8)
                                    for p in range(1, wide):
                                        along = -u[i0 + p] * u[i0 + q]
                                        if p == q:
                                            along += 1.0
                                        _set(B, (c + q) * wide_most + p - 1, g * scale[i0 + p] * along)
                _sync()
                # The way to go: (I + B' A B) y = -B' A (l - f), dl = f - l - B y.
                for i in range(lane, n, lanes):
                    s = float(0.0)
                    if pass_ == 0:
                        s = at[i] - free[w, pick[w, i]]
                    e = i * (i + 1) // 2
                    for j in range(n):
                        s += A[e] * (l[j] - f[j])
                        e += wp.where(j < i, 1, j + 1)
                    _set(v, i, s)
                for e in range(lane, m * (m + 1) // 2, lanes):
                    pair = int(pairs[e])
                    c, o = pair >> 8, pair & 255
                    rc, ro = int(col[c] & 255), int(col[o] & 255)
                    s = float(0.0)
                    if c == o:
                        s = 1.0
                    for p in range(col[c] >> 8):
                        t = float(0.0)
                        for q in range(col[o] >> 8):
                            t += A[_at(rc + p, ro + q)] * B[o * wide_most + q]
                        s += B[c * wide_most + p] * t
                    _set(S, e, s)
                _sync()
                for c in range(lane, m, lanes):
                    s = float(0.0)
                    for p in range(col[c] >> 8):
                        s -= B[c * wide_most + p] * v[(col[c] & 255) + p]
                    _set(y, c, s)
                _sync()
                for back in range(m):
                    k = m - 1 - back
                    row = k * (k + 1) // 2
                    inverse = 1.0 / S[row + k]
                    yk = y[k] * inverse
                    for e in range(lane, row, lanes):
                        pair = int(pairs[e])
                        _set(S, e, S[e] - S[row + (pair >> 8)] * S[row + (pair & 255)] * inverse)
                    for i in range(lane, k, lanes):
                        _set(y, i, y[i] - S[row + i] * yk)
                    _sync()
                for k in range(m):
                    yk = y[k] / S[k * (k + 1) // 2 + k]
                    if lane == 0:
                        _set(u, k, yk)
                    for i in range(k + 1 + lane, m, lanes):
                        _set(y, i, y[i] - S[i * (i + 1) // 2 + k] * yk)
                    _sync()
                for b in range(lane, nb, lanes):
                    i0 = int(begin[b])
                    for i in range(i0, begin[b + 1]):
                        s = f[i] - l[i]
                        for c in range(cols[b] & 255, (cols[b] & 255) + (cols[b] >> 8)):
                            p = i - (col[c] & 255)
                            if p >= 0 and p < (col[c] >> 8):
                                s -= B[c * wide_most + p] * u[c]
                        _set(y, i, s)
                _sync()
                for i in range(lane, n, lanes):
                    s = float(0.0)
                    e = i * (i + 1) // 2
                    for j in range(n):
                        s += A[e] * y[j]
                        e += wp.where(j < i, 1, j + 1)
                    _set(v, i, s)
                _sync()
                if pass_ == 0:
                    for i in range(lane, n, lanes):
                        _set(l, i, y[i])
                        _set(at, i, free[w, pick[w, i]] + v[i])
                    _sync()
                    turn = 1
                    continue
                along_l, along_dl, along_f = float(0.0), float(0.0), float(0.0)
                for i in range(lane, n, lanes):
                    along_l += v[i] * l[i]
                    along_dl += v[i] * y[i]
                    along_f += v[i] * f[i]
                summed = _sums(wp.vec3(along_l, along_dl, along_f), notes, lane)
                along_l, along_dl = float(summed[0]), float(summed[1])
                slope0 = along_l - summed[2]
                turn += 1
                far = float(1.0)
                # Near enough: the last step is taken whole, and is the end.
                done = not (-slope0 > goal)
                if not done:
                    # How far along it the cost is least, by Newton's rule between two ends.
                    lo, hi = float(0.0), float(FAR)
                    for look in range(looks):
                        slope, curve = float(0.0), float(0.0)
                        for b in range(lane, nb, lanes):
                            i0 = int(begin[b])
                            wide = begin[b + 1] - i0
                            vi = float(v[i0])
                            x, d = at[i0] + far * vi, float(D[i0])
                            if what[i0] == FRICTION:
                                most = float(scale[i0])
                                push = -d * x
                                slope -= wp.clamp(push, -most, most) * vi
                                if wp.abs(push) <= most:
                                    curve += d * vi * vi
                            elif what[i0] == ONE_SIDED:
                                if x < 0.0:
                                    slope += d * x * vi
                                    curve += d * vi * vi
                            else:
                                mu = float(scale[i0])
                                N, dN = mu * x, mu * vi
                                TT, TV, VV = float(0.0), float(0.0), float(0.0)
                                for p in range(1, wide):
                                    t = (at[i0 + p] + far * v[i0 + p]) * scale[i0 + p]
                                    dt = v[i0 + p] * scale[i0 + p]
                                    TT += t * t
                                    TV += t * dt
                                    VV += dt * dt
                                T = wp.sqrt(TT)
                                if N >= mu * T:
                                    pass
                                elif mu * N + T <= 0.0:
                                    for p in range(wide):
                                        dp = D[i0 + p] * v[i0 + p]
                                        slope += dp * (at[i0 + p] + far * v[i0 + p])
                                        curve += dp * v[i0 + p]
                                else:
                                    stiff = d / (mu * mu * (1.0 + mu * mu))
                                    dT = TV / T
                                    short, dshort = N - mu * T, dN - mu * dT
                                    slope += stiff * short * dshort
                                    curve += stiff * (dshort * dshort - mu * short * wp.max(VV - dT * dT, 0.0) / T)
                        both = _sums(wp.vec3(slope, curve, 0.0), notes, lane)
                        slope = along_l + far * along_dl + both[0]
                        curve = along_dl + both[1]
                        if wp.abs(slope) <= 0.1 * wp.abs(slope0):
                            break
                        if slope < 0.0:
                            lo = far
                        else:
                            hi = far
                        next_ = far - slope / wp.max(curve, 1.0e-30)
                        if next_ > lo and next_ < hi:
                            far = next_
                        elif hi < FAR:
                            far = 0.5 * (lo + hi)
                        else:
                            far = 2.0 * far
                for i in range(lane, n, lanes):
                    _set(l, i, l[i] + far * y[i])
                    _set(at, i, at[i] + far * v[i])
                _sync()
                if done:
                    break
            if lane == 0:
                took[w] = turn
            for i in range(lane, n, lanes):
                r = int(pick[w, i])
                li = float(l[i])
                force[w, r] = li
                if li != 0.0:
                    adr = int(J_rowadr[w, r])
                    for e in range(J_rownnz[w, r]):
                        value = float(J[w, 0, adr + e])
                        if value != 0.0:
                            wp.atomic_add(qfrc, w, J_colind[w, 0, adr + e], value * li)

    return newton


class RowSolver:
    """`step2` in place of `mjw.step2` for the worlds of `m`, `d` (the module's text). `caps`: how many
    rows that count the kernels hold: a common world's, a crowded one's and a heap's, the last as many as a
    block of the card has room for (a shared memory of 101 KB); a world with more keeps the first of
    them and is counted (`crowded`); `busiest`, the most any world had. `every` keeps the rows that
    cannot matter too, for the check alone."""

    def __init__(self, mjm, worlds: int, njmax: int, device: str, caps=(24, 64, 144), rounds: int = 30, looks: int = 12,
                 goal: float = 1.0e-3, every: bool = False):
        nv, ntree = mjm.nv, mjm.ntree
        if ntree > 2 or mjm.neq or mjm.opt.noslip_iterations:
            raise NotImplementedError("the row solver knows worlds of one or two trees, without equalities or noslip")
        nnz, adr, col = mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind
        a = lambda x, dtype=wp.int32: wp.array(np.ascontiguousarray(x), dtype=dtype, device=device)  # noqa: E731
        self.device, self.W, self.caps = device, worlds, caps
        # The blocks that share the crowded worlds, about one world in eighty, and the heaps, which most
        # steps have none of: each holds five and twenty times as much as a common world's, so few fit on
        # the card at once.
        self.few_blocks = [min(worlds, max(64, worlds // 16)), min(worlds, 24)]
        self.dofadr, self.dofnum = a(mjm.tree_dofadr), a(mjm.tree_dofnum)
        self.second = int(mjm.tree_dofadr[1]) if ntree > 1 else nv
        self.nnz, self.adr, self.col = a(nnz), a(adr), a(col)
        self.ntree, self.chain, self.most = ntree, int(nnz.max()), njmax
        biggest = max(caps + (int(nnz.max()),))
        low = np.tril_indices(biggest)
        self.pairs = a(low[0] << 8 | low[1])
        # How many joints two chains share, from the hips out.
        chains = [set(col[adr[k]: adr[k] + nnz[k]]) for k in range(nv)]
        self.common = a(np.array([[len(chains[i] & chains[j]) for j in range(nv)] for i in range(nv)]))
        # Each joint's row with its ancestors by their places in the fighter; which entries each joint's
        # elimination takes from which, and each step back out from the hips, one number each.
        base = np.repeat(adr[mjm.tree_dofadr], mjm.tree_dofnum)
        first = np.repeat(mjm.tree_dofadr, mjm.tree_dofnum)
        self.near = a(np.concatenate([col[adr[k]: adr[k] + nnz[k]] - first[k] for k in range(nv)]))
        self.row_of = a(np.concatenate([np.append(np.full(nnz[k] - 1, k - first[k]), first[k] - k - 1) for k in range(nv)]))
        takes = [[(adr[col[adr[k] + p]] - base[k] + q) << 10 | p << 5 | q for p in range(nnz[k] - 1) for q in range(p + 1)]
                 for k in range(nv)]
        self.takes_at, self.takes = a(np.cumsum([0] + [len(t) for t in takes[:-1]])), a(sum(takes, []) or [0])
        levels, steps, steps_at = self.chain - 1, [], np.zeros((ntree, self.chain), dtype=np.int32)
        for t in range(ntree):
            mine = range(mjm.tree_dofadr[t], mjm.tree_dofadr[t] + mjm.tree_dofnum[t])
            for level in range(levels):
                steps_at[t, level] = len(steps)
                steps += [(adr[k] - base[k] + level) << 16 | (k - first[k]) << 8 | (col[adr[k] + level] - first[k])
                          for k in mine if nnz[k] - 1 > level]
            steps_at[t, levels] = len(steps)
        self.steps, self.steps_at = a(steps or [0]), a(steps_at)
        ends = mjm.tree_dofadr + mjm.tree_dofnum - 1
        entries = int((adr[ends] + nnz[ends] - adr[mjm.tree_dofadr]).max())
        dofs = int(mjm.tree_dofnum.max())
        self.goal = goal * float(mjm.stat.meaninertia) * nv
        self.factor = _factor_kernel(entries, dofs, levels, True)
        self.factor_only = _factor_kernel(entries, dofs, levels, False)
        self.accelerations = _accelerations_kernel(entries, dofs, levels)
        self.rows = _rows_kernel(self.chain, njmax, *caps, every)
        self.newton = _newton_kernel(caps[0], NARROW, -1, self.chain, rounds, looks)
        self.newton_apart = [_newton_kernel(cap, WIDE, size, self.chain, rounds, looks) for size, cap in enumerate(caps[1:])]
        f = lambda *shape: wp.zeros((worlds,) + shape, dtype=wp.float32, device=device)  # noqa: E731
        i = lambda *shape: wp.zeros((worlds,) + shape, dtype=wp.int32, device=device)  # noqa: E731
        self.L, self.x0, self.root, self.leaf = f(mjm.nC), f(nv), f(njmax, 2 * self.chain), i(njmax, 2)
        self.free, self.warm = f(njmax), f(njmax)
        self.pick, self.first, self.begins, self.count, self.blocks = i(njmax), i(njmax), i(njmax + 1), i(), i()
        self.crowded, self.apart = i(), i()
        self.many = wp.zeros((2, worlds), dtype=int, device=device)
        self.listed, self.busiest = wp.zeros(2, dtype=int, device=device), wp.zeros(1, dtype=int, device=device)
        self.deriv, self.x = f(mjm.nC), f(nv)

    def solve(self, M, smooth, before, efc, contact, nefc, cone_share, x, Mx, qfrc, force, took) -> None:
        """The accelerations `x`, M x, the rows' pull on the joints and each row's force."""
        W, block, dev = self.W, dict(block_dim=LANES), self.device
        self._factored(self.factor, M, smooth, self.x0)
        self.listed.zero_()
        wp.launch_tiled(self.rows, dim=W, device=dev, inputs=[
            self.second, self.nnz, self.adr, self.col, nefc, efc.type, efc.id, contact.efc_address, efc.aref, efc.J_rownnz,
            efc.J_rowadr, efc.J_colind, efc.J, self.L, self.x0, before, self.root, self.leaf, self.free, self.warm,
            self.pick, self.first, self.begins, self.count, self.blocks, self.many, self.listed, self.apart,
            self.crowded, self.busiest], **block)
        qfrc.zero_()
        force.zero_()

        def newton(kernel, slots: int, lanes: int) -> None:
            wp.launch_tiled(kernel, dim=slots, device=dev, inputs=[
                self.pairs, self.common, cone_share, self.goal, slots, self.many, self.listed, self.apart, self.count, self.blocks, self.pick,
                self.first, self.begins, efc.type, efc.id, contact.friction, efc.D, efc.frictionloss, self.leaf, self.root,
                self.free, self.warm, efc.J_rownnz, efc.J_rowadr, efc.J_colind, efc.J, force, qfrc, took], block_dim=lanes)

        # The crowded worlds' rounds take the longest: beside the others', where a graph is made.
        side = side_stream(wp.get_device(dev))
        if side is not None:
            with wp.ScopedStream(side):
                for kernel, slots in zip(self.newton_apart, self.few_blocks):
                    newton(kernel, slots, LANES_CROWD)
            newton(self.newton, W, LANES)
            wp.wait_stream(side)
        else:
            newton(self.newton, W, LANES)
            for kernel, slots in zip(self.newton_apart, self.few_blocks):
                newton(kernel, slots, LANES_CROWD)
        wp.launch_tiled(self.accelerations, dim=(W, self.ntree), device=dev, inputs=[
            self.dofadr, self.dofnum, self.nnz, self.adr, self.near, self.steps_at, self.steps, self.L, self.x0, qfrc, smooth, x,
            Mx], **block)

    def _factored(self, kernel, M, rhs, x) -> None:
        wp.launch_tiled(kernel, dim=(self.W, self.ntree), device=self.device, inputs=[
            self.dofadr, self.dofnum, self.nnz, self.adr, self.near, self.row_of, self.takes_at, self.takes, self.steps_at,
            self.steps, M, rhs, self.L, x], block_dim=LANES)

    def implicit(self, deriv, Mx, x) -> None:
        """The implicit step's accelerations, its matrix factored as M is."""
        self._factored(self.factor_only, deriv, Mx, x)

    def step2(self, m, d) -> None:
        """`mjw.step2`, the rows solved here (`m.opt.run_qacc_smooth` off, so that MJWarp factors nothing
        itself)."""
        forward.fwd_actuation(m, d)
        forward.fwd_acceleration(m, d)
        # The step's end needs how the forces change with the speeds, which hangs on no constraint: beside
        # the solver too.
        side = side_stream(wp.get_device(self.device))
        if side is not None:
            with wp.ScopedStream(side):
                derivative.deriv_smooth_vel(m, d, self.deriv)
        else:
            derivative.deriv_smooth_vel(m, d, self.deriv)
        self.solve(d.M, d.qfrc_smooth, d.qacc_warmstart, d.efc, d.contact, d.nefc, m.opt.impratio_invsqrt, d.qacc, d.efc.Ma,
                   d.qfrc_constraint, d.efc.force, d.solver_niter)
        # The implicit step (`forward.implicit`, `implicitfast`).
        self.implicit(self.deriv, d.efc.Ma, self.x)
        forward._advance(m, d, self.x)
