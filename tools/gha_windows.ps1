$ErrorActionPreference = "Stop"

conda config --set channel_priority strict
conda env update --name quivira --file environment.yml

Push-Location $env:TEMP
try {
    python -c "import quivira; result = quivira.test.run_test_suite(); raise SystemExit(not result.wasSuccessful())"
}
finally {
    Pop-Location
}