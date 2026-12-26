#!/bin/bash
# Command Line Tools for Xcode
short=0
if [[ $(type -t pkgutil) == file ]]; then
  if pkgutil --pkgs=com.apple.pkg.CLTools_Executables >/dev/null 2>&1; then
    long=$(pkgutil --pkg-info=com.apple.pkg.CLTools_Executables 2>/dev/null | awk '/version:/ {print $2}')
    short="${long:0:2}"
  fi
fi
if [[ "$short" == "15" ]]; then
   echo "-ld_classic"
fi
