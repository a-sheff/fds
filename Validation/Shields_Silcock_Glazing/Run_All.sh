#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG -p 2 $QUEUE -d $INDIR Shields_Silcock_Float.fds
$QFDS $DEBUG -p 2 $QUEUE -d $INDIR Shields_Silcock_Tempered.fds

echo FDS cases submitted
