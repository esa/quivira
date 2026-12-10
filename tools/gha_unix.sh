#!/usr/bin/env bash

set -euo pipefail
set -x

conda config --set channel_priority strict
conda env update --name quivira --file environment.yml

(
    cd "${HOME}"
    python -c "import quivira; result = quivira.test.run_test_suite(); raise SystemExit(not result.wasSuccessful())"
)