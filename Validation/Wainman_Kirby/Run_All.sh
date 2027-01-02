#!/bin/bash

export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR Wainman_Kirby_DS80.fds
$QFDS $DEBUG $QUEUE -d $INDIR Wainman_Kirby_DS89.fds

echo FDS cases submitted
