# Matrix Spaces — RREF Tool

A small client-side web app for computing linear algebra subspaces using Reduced Row Echelon Form (RREF).

Features
- Compute RREF for any numeric matrix (handles rectangular and rank-deficient cases).
- Compute Row Space, Column Space, Null Space, and Left Null Space.
- Math formatted output via MathJax.
- Small, dependency-free JavaScript implementation (no build step required).

Files
- `index.html` — app UI and entry point.
- `css/style.css` — basic styles.
- `js/app.js` — main logic: RREF, space computations, UI wiring.

Usage
1. Open `index.html` in a browser (double-click or serve with a static server).
2. Enter matrix dimensions, fill values (or use the example), then click "Compute Spaces".
3. Results render as LaTeX via MathJax.

Developer notes / API
- Exposed window functions (for quick console use):
  - `getMatrixInput()` — reads the UI matrix into a JS array.
  - `rref(A)` — returns the RREF of matrix `A`.
  - `findRowSpace(A)`, `findColumnSpace(A)`, `findNullSpace(A)`, `findLeftNullSpace(A)` — compute respective spaces.
- Numerical tolerance: the code treats absolute values below 1e-10 as zero to reduce floating-point noise.
- The RREF algorithm scans columns left-to-right and tracks pivot columns correctly for rectangular matrices.

Notes
- Left/right-inverse computation was added previously but later removed; only subspace computations remain.
- This project is intended for educational/interactive use and small matrices; it is not optimized for large-scale numeric work.

