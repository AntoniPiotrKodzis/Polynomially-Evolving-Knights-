Polynomially Evolving Knights on the Square Spiral

Compile polynomial_knights.tex twice with pdflatex, in this directory.
The figures are already included. No computations are required to compile.

To regenerate figures (Python with numpy, matplotlib, pillow):
    python make_figures.py

The data/ directory contains the original 1000 x 1000 simulation arrays
for all fifteen cases (NPZ), spiral ordering, and the CSV summaries.
Data fields: occupancy (0 empty, 1 black, 2 red); birth (chronological turn,
1-based, 0 for empty); attacks (black/red); reverse_newborn (black/red
reverse exclusion fields); attack_toggles; joint_toggles;
local_exclusion_toggles (black, red, joint); history (zero-based spiral ranks);
conflict (source and destination flat indices, displacement), stop code.
Coordinates in the arrays are (row, column); row increases with lattice y.

To repeat the million-cell experiments, use python data/simulate.py
and python data/report.py (requires numpy, numba and pillow).
The earlier simulation code is specialized to the listed nondecreasing
polynomials and their finite-board cutoff; it is not a general solver for
arbitrary positive integer polynomials.

search_knights.py is the bounded coefficient-search program;
knight_search_log.txt and knight_search_results.npy are its archived outputs.
The latter records only trajectories reaching at least 100 insertions.
verify_knights.py independently implements the unbounded spiral for small runs.
The full search was not independently rerun during manuscript preparation;
selected cases were verified using the independent implementation.
