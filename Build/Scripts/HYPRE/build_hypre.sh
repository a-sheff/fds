#!/bin/bash
HYPRE_LIB_TAG=v3.0.0

HYPRE_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_SCRIPTS_DIR="$(cd "$HYPRE_SCRIPTS_DIR/.." && pwd)"

CONFMAKE=$1
CLEAN_HYPRE=$2

dir="$(pwd)"

echo "CLEAN_HYPRE = $CLEAN_HYPRE"
if [ "$CLEAN_HYPRE" = true ]; then
  echo "Removing hypre library ..."
  rm -rf "$FIREMODELS/libs/hypre"
fi

echo "Checking for hypre library..."

if [ -d "$FIREMODELS/libs/hypre/$HYPRE_LIB_TAG" ]; then
  echo "Hypre library exists.  Skipping hypre build."
  HYPRE_VERSION="$HYPRE_LIB_TAG"
  export HYPRE_HOME="$FIREMODELS/libs/hypre/$HYPRE_VERSION"
  echo "Hypre library: $HYPRE_HOME"
  return 0
else
  echo "Hypre library does not exist."
fi

echo "Checking for hypre repository..."

if [ -d "$FIREMODELS/hypre" ]; then
  echo "Hypre repository exists. Building hypre library."

  # Check CMake version.
  source "$BUILD_SCRIPTS_DIR/check_cmake_version.sh"

  cd "$FIREMODELS/hypre" || exit 1
  # Handle possible corrupted state of repository
  if git branch | grep -q "* master"; then
    echo "On master branch"
  else
    git checkout master
  fi
  git checkout .
  git clean -dxf
  if [[ "$(git tag -l "$HYPRE_LIB_TAG")" == "$HYPRE_LIB_TAG" ]]; then
    echo "Checking out $HYPRE_LIB_TAG"
    git checkout "$HYPRE_LIB_TAG"
  else
    echo "Your HYPRE repository is not up to date with the required tag: $HYPRE_LIB_TAG."
    echo "The FDS build requires HYPRE version $HYPRE_LIB_TAG. Please update your HYPRE repository."
    exit 1
  fi
  mkdir -p "$FIREMODELS/hypre/build"
  cd "$FIREMODELS/hypre/build" || exit 1
  export HYPRE_VERSION="$(git describe)"
  echo "Cleaning hypre repository..."
  rm -rf "$FIREMODELS/hypre/build/"*
  cp "$HYPRE_SCRIPTS_DIR/$CONFMAKE" .
  ./"$CONFMAKE"
  # get back from detached HEAD state
  cd "$FIREMODELS/hypre" || exit 1
  git checkout master
  cd "$dir" || exit 1
  export HYPRE_HOME="$FIREMODELS/libs/hypre/$HYPRE_VERSION"
  echo "Hypre library: $HYPRE_HOME"
  return 0
else
  echo "Hypre repository does not exist."
fi
