#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR Mealy_Gottuk_Gasoline_Concrete.fds
$QFDS $DEBUG $QUEUE -d $INDIR Mealy_Gottuk_Heptane_DeepPool.fds
$QFDS $DEBUG $QUEUE -d $INDIR Mealy_Gottuk_Heptane_Glass.fds

echo FDS cases submitted
