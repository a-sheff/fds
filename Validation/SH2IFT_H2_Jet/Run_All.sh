#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG -p 2 $QUEUE -d $INDIR SH2IFT_H2_Jet_45deg.fds
$QFDS $DEBUG -p 2 $QUEUE -d $INDIR SH2IFT_H2_Jet_Horiz.fds

echo FDS cases submitted
