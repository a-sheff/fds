#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG -p 8 $QUEUE -d $INDIR MaCFP4_Ethylene_14cm.fds
$QFDS $DEBUG -p 8 $QUEUE -d $INDIR MaCFP4_Methanol_30cm.fds

echo FDS cases submitted
