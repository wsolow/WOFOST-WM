#!/bin/bash
# Regenerate every online-learning figure (plots whatever runs have finished).
set -e
cd "$(dirname "$0")"
./exp2.sh && ./exp3.sh && ./exp4.sh
