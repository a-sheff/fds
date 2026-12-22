#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG -p 6 $QUEUE -d $INDIR NIST_Dragon_Lofting_0ms.fds
$QFDS $DEBUG -p 6 $QUEUE -d $INDIR NIST_Dragon_Lofting_6ms.fds
$QFDS $DEBUG -p 6 $QUEUE -d $INDIR NIST_Dragon_Lofting_9ms.fds

echo FDS cases submitted
