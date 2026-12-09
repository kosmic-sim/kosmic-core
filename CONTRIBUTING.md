# Contributing to Kosmic

1. All C++20 code must compile cleanly with `-std=c++20 -O2 -fopenmp -Wall -Wextra -Wpedantic -Wconversion -Werror -fno-fast-math -ffp-contract=off`.
2. Preserve `ADR-0006` conventions (`(-,+,+,+)` metric, natural Heaviside–Lorentz units, reduced $M_{\mathrm{Pl}}$) and `ADR-0008` `ApproximationTag` declarations.
3. Run `./scripts/setup.sh` and `PYTHONPATH=python python3 python/tests/test_dsl_and_measurements.py` before opening a pull request.
