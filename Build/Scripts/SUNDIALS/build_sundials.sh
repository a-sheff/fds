#!/bin/bash
SUNDIALS_LIB_TAG=v7.5.0

SUNDIALS_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_SCRIPTS_DIR="$(cd "$SUNDIALS_SCRIPTS_DIR/.." && pwd)"

CONFMAKE=$1
CLEAN_SUNDIALS=$2

dir="$(pwd)"

echo "CLEAN_SUNDIALS = $CLEAN_SUNDIALS"
if [ "$CLEAN_SUNDIALS" = true ]; then
  echo "Removing sundials library ..."
  rm -rf "$FIREMODELS/libs/sundials"
  rm -rf "$FIREMODELS/sundials/BUILDDIR"
fi

echo "Checking for sundials library..."

if [ -d "$FIREMODELS/libs/sundials/$SUNDIALS_LIB_TAG" ]; then
  echo "Sundials library exists.  Skipping sundials build."
  SUNDIALS_VERSION="$SUNDIALS_LIB_TAG"
  export SUNDIALS_HOME="$FIREMODELS/libs/sundials/$SUNDIALS_VERSION"
  echo "Sundials library: $SUNDIALS_HOME"
  return 0
else
  echo "Sundials library does not exist."
fi

echo "Checking for sundials repository..."

if [ -d "$FIREMODELS/sundials" ]; then
  echo "Sundials repository exists. Building sundials library."

  # Check CMake version.
  source "$BUILD_SCRIPTS_DIR/check_cmake_version.sh"

  cd "$FIREMODELS/sundials" || exit 1
  # Handle possible corrupted state of repository
  if git branch | grep -q "* main"; then
    echo "On main branch"
  else
    git checkout main
  fi
  git checkout .
  git clean -dxf
  if [[ "$(git tag -l "$SUNDIALS_LIB_TAG")" == "$SUNDIALS_LIB_TAG" ]]; then
    echo "Checking out $SUNDIALS_LIB_TAG"
    git checkout "$SUNDIALS_LIB_TAG"
  else
    echo "Your SUNDIALS repository is not up to date with the required tag: $SUNDIALS_LIB_TAG."
    echo "The FDS build requires SUNDIALS version $SUNDIALS_LIB_TAG. Please update your SUNDIALS repository."
    exit 1
  fi
  mkdir -p "$FIREMODELS/sundials/BUILDDIR"
  cd "$FIREMODELS/sundials/BUILDDIR" || exit 1
  echo "Creating library directory..."
  export SUNDIALS_VERSION="$(git describe)"
  echo "Cleaning sundials repository..."
  rm -rf "$FIREMODELS/sundials/BUILDDIR/"*
  cp "$SUNDIALS_SCRIPTS_DIR/$CONFMAKE" .
  ./"$CONFMAKE"
  # get back from detached HEAD state
  cd "$FIREMODELS/sundials" || exit 1
  git checkout main
  cd "$dir" || exit 1
  export SUNDIALS_HOME="$FIREMODELS/libs/sundials/$SUNDIALS_VERSION"
  echo "Sundials library: $SUNDIALS_HOME"
  return 0
else
  echo "Sundials repository does not exist."
fi
