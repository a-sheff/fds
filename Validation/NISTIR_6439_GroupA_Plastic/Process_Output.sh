#!/bin/bash
PDIR=../../../out
CUR="$(pwd)"
DIR="$(basename "$CUR")"

DDIR=Current_Results
WDIR="$PDIR/$DIR"
cp "$DDIR"/NISTIR_6439*hrr.csv "$WDIR"
cp "$DDIR"/NISTIR_6439*devc.csv "$WDIR"
cp "$DDIR"/*git.txt "$WDIR"
