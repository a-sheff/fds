#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG -p 6 $QUEUE -d $INDIR CHRISTIFIRE_HW_1.fds
$QFDS $DEBUG -p 6 $QUEUE -d $INDIR CHRISTIFIRE_MT_1.fds

echo FDS cases submitted
