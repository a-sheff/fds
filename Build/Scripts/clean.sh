#!/bin/bash
dir=$1

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR/../.." || exit 1
GITROOT="$(pwd)"

cd "$GITROOT/Build/$dir" || exit 1
git clean -dxf
