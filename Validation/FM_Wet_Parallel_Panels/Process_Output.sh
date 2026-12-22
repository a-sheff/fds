#!/bin/bash
PDIR=../../../out
CUR="$(pwd)"
DIR="$(basename "$CUR")"

DDIR=Current_Results
WDIR="$PDIR/$DIR"
cp "$DDIR"/FM_Wet_Parallel_Panels*hrr.csv "$WDIR"
cp "$DDIR"/FM_Wet_Parallel_Panels*devc.csv "$WDIR"
if compgen -G "$DDIR/FM_Wet_Parallel_Panels*line.csv" > /dev/null; then
  cp "$DDIR"/FM_Wet_Parallel_Panels*line.csv "$WDIR"
fi
cp "$DDIR"/*git.txt "$WDIR"
