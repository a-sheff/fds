#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -p 4 -d $INDIR NISTIR4833_Office.fds
$QFDS $DEBUG $QUEUE -p 4 -d $INDIR NISTIR4833_WoodCrib.fds

echo FDS cases submitted
