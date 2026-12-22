#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR FM_Wet_Parallel_Panels_Dry.fds
$QFDS $DEBUG $QUEUE -d $INDIR FM_Wet_Parallel_Panels_3p7gs.fds
$QFDS $DEBUG $QUEUE -d $INDIR FM_Wet_Parallel_Panels_6p8gs.fds
$QFDS $DEBUG $QUEUE -d $INDIR FM_Wet_Parallel_Panels_13p5gs.fds

echo FDS cases submitted
