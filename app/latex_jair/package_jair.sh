#!/bin/sh
# Build the JAIR submission PDF, build/submission.pdf, inside the TeX Live container:
#   docker compose exec paper latex_jair/package_jair.sh
# Refuses while \todo{}s remain, or when the build has undefined references, citations or results.
set -e
cd "$(dirname "$0")"
if grep -rn '\\todo{' main.tex abstract.tex sections/; then
	echo "Refusing to package: TODO markers remain (listed above)."
	exit 1
fi
./build.sh
if grep -E 'undefined|Undefined result' build/main.log; then
	echo "Refusing to package: the build has undefined references, citations or results (listed above)."
	exit 1
fi
cp build/main.pdf build/submission.pdf
echo "OK: build/submission.pdf ($(du -h build/submission.pdf | cut -f1))"
