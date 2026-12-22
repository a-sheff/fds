#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG -p 4 $QUEUE -d $INDIR NIST_CLT_Room_1_1.fds
$QFDS $DEBUG -p 4 $QUEUE -d $INDIR NIST_CLT_Room_1_6.fds

echo FDS cases submitted
