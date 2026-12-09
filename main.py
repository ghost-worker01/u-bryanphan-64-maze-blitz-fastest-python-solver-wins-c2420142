"""64-Maze Blitz: fastest exact shortest-path solver for a batch of grid mazes.

I/O contract (per the bounty rules; the listing's stdin/stdout sample check is
also supported as a fallback):
  - Grading: read the batch from /input/<id>.in (the only file in /input) and
    write one answer line per maze to /output/<id>.out.
  - Sample check: when /input holds no .in file, read stdin and write stdout.
  - Input: line 1 is T (1..64); each maze is "R C" then R lines of C chars
    ('.' open, '#' wall, 'S' start, 'E' exit). Output: the fewest
    4-directional steps from S to E per maze, or -1 if unreachable.

Algorithm (exact BFS, no heuristics, no randomness, no network, stdlib only):
  - Whole-grid single-int bitset BFS. The grid is one Python int; each bit is
    a cell, and one BFS layer is a handful of bigint ops, so a layer costs
    O(cells / 64) instead of O(cells). The layout uses a guard column of
    zero bits on each side of every row (stride C+2), so a shift by 1 or by
    the stride can never wrap a bit into a live cell of another row.
  - The unvisited-open set is kept as one int UNVIS and updated with XOR:
    each new frontier is by construction a subset of UNVIS, so
    UNVIS ^= frontier clears exactly the cells just visited -- no bigint
    inversion (~x) anywhere in the hot loop.
  - Long thin corridors are bad for bitset BFS (one layer per step, each
    layer still paying for the whole grid width). If after 256 layers the
    frontier is thin (<= 64 cells) and the visited set is still small
    (<= 2000 cells -- a genuinely corridor-like maze, not a branchy one
    that merely narrows), restart with a plain per-cell BFS on a flat
    padded bytearray, which walks a corridor in O(cells). The restart is
    exact: plain BFS layer by layer gives the same shortest distance.
"""

import os
import sys

TR = bytes(48 if i == 35 else 49 for i in range(256))  # '#' -> '0', else '1'
TRW = bytes(1 if i in (35, 1) else 0 for i in range(256))  # '#' / pad -> 1, else 0


def solve_flat(wall, W, s, e):
    """One-sided per-cell BFS on a flat padded bytearray.

    wall is 1 for a wall (or already visited) and 0 for open; the padding
    border stays 1, so neighbour indices never leave the array. Exact.
    """
    frontier = [s]
    d = 0
    while frontier:
        d += 1
        nxt = []
        ap = nxt.append
        for p in frontier:
            q = p - 1
            if not wall[q]:
                if q == e:
                    return d
                wall[q] = 1
                ap(q)
            q = p + 1
            if not wall[q]:
                if q == e:
                    return d
                wall[q] = 1
                ap(q)
            q = p - W
            if not wall[q]:
                if q == e:
                    return d
                wall[q] = 1
                ap(q)
            q = p + W
            if not wall[q]:
                if q == e:
                    return d
                wall[q] = 1
                ap(q)
        frontier = nxt
    return -1


def solve_maze(rows, R, C):
    """Shortest S->E distance for one maze; rows are the R raw row byte-lines."""
    S = C + 2  # stride with one guard column on each side
    N = R * S
    # '#' guards translate to '0', so the guard columns are closed in OPEN.
    graw = b"".join(b"#" + row + b"#" for row in rows)
    OPEN = int(graw.translate(TR), 2)
    si = graw.find(b"S")
    ei = graw.find(b"E")
    sbit = 1 << (N - 1 - si)
    ebit = 1 << (N - 1 - ei)
    UNVIS = OPEN ^ sbit  # open cells not yet visited (S removed)
    F = sbit
    d = 0
    while True:
        d += 1
        # One layer, four neighbours at once: the guard columns (zero bits)
        # absorb the <<1 / >>1 spill at row edges, so the four shifts can be
        # OR'd together with no per-row mask -- the only mask is the UNVIS
        # AND, which also drops walls and already-visited cells in one step.
        nf = ((F << 1) | (F >> 1) | (F << S) | (F >> S)) & UNVIS
        if nf & ebit:
            return d
        if not nf:
            return -1
        UNVIS ^= nf
        F = nf
        if d == 256 and nf.bit_count() <= 64 and (OPEN ^ UNVIS).bit_count() <= 2000:
            # Long thin corridor: per-cell BFS is cheaper from here on.
            W = C + 2
            raw = b"\x01" * W + b"".join(b"\x01" + row + b"\x01" for row in rows) + b"\x01" * W
            wall = bytearray(raw.translate(TRW))
            s = raw.find(b"S")
            e = raw.find(b"E")
            wall[s] = 1
            return solve_flat(wall, W, s, e)


def solve(data):
    data = data.replace(b"\r\n", b"\n")
    lines = data.split(b"\n")
    n = len(lines)
    pos = 0
    while pos < n and lines[pos] == b"":
        pos += 1
    T = int(lines[pos])
    pos += 1
    out = []
    for _ in range(T):
        while pos < n and lines[pos] == b"":
            pos += 1
        r, c = lines[pos].split()
        R = int(r)
        C = int(c)
        pos += 1
        rows = lines[pos:pos + R]
        pos += R
        out.append(str(solve_maze(rows, R, C)))
    return "\n".join(out) + "\n"


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
        if names:
            name = names[0]
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            res = solve(data)
            os.makedirs("/output", exist_ok=True)
            with open(os.path.join("/output", name[:-3] + ".out"), "wb") as fh:
                fh.write(res.encode())
            return
    if sys.stdin.isatty():
        return
    data = sys.stdin.buffer.read()
    if data:
        sys.stdout.write(solve(data))


if __name__ == "__main__":
    main()
