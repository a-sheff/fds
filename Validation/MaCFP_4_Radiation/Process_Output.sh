#!/bin/bash
PDIR=../../../out
CUR="$(pwd)"
DIR="$(basename "$CUR")"

DDIR=Current_Results
WDIR="$PDIR/$DIR"
mkdir -p $WDIR
cp $DDIR/*_devc.csv $WDIR 2>/dev/null
cp $DDIR/*_hrr.csv $WDIR 2>/dev/null
cp $DDIR/*_line.csv $WDIR 2>/dev/null
cp "$DDIR"/*_git.txt "$WDIR"
