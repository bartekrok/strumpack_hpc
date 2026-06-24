# STRUMPACK Sparse Solver Benchmark

Benchmark rozwiązywania układów liniowych `Ax = b` z biblioteką STRUMPACK
dla macierzy rzadkich w formacie binarnym projektu STRUMPACK/combline.

## Wymagania

- Linux (testowane na VM, 8 rdzeni, 16 GB RAM)
- GCC/Clang z C++17
- CMake >= 3.16
- STRUMPACK (zainstalowany, ze wsparciem `double`)
- OpenMP
- Zależności STRUMPACK: METIS, BLAS/LAPACK (zgodnie z instalacją)

## Format plików

### Macierz `A` (COO, real double)

| offset | zawartość |
|--------|-----------|
| 0 | `[N, M, NNZ]` int64 |
| 24 | marker (0x00 = real) |
| 25 | `col[NNZ]` int64 |
| 25+8·NNZ | `row[NNZ]` int64 |
| 25+16·NNZ | `val[NNZ]` double |

Rozmiar: `25 + 24·NNZ` bajtów.

### Wektor `b`

Obsługiwane warianty:

1. Gęsty bez nagłówka: `N·8` bajtów
2. Gęsty z nagłówkiem: `8` (N int64) + `1` (marker) + `N·8` (wartości)
3. Rzadki: `header + idx[] + val[]` (jak macierz)

Przykład projektu: `combline_Filter_6pole_coarse_L1_b.bin` — 9 B nagłówek + gęsty wektor (437 niezerów).

## Budowanie

```bash
export STRUMPACK_ROOT=/sciezka/do/strumpack
export OMP_NUM_THREADS=8
./build.sh