#!/usr/bin/env bash

set -euo pipefail
set -x

conda config --set channel_priority strict
conda env update --name quivira --file environment.yml
python -m sphinx -b html doc doc/_build/html