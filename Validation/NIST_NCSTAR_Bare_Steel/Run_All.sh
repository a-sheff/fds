#!/bin/bash

export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR NCSTAR_1_5B_Test_1.fds

echo FDS cases submitted
