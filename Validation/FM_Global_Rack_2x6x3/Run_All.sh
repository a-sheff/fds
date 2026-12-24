#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -p 4 -d $INDIR FM_Rack_ADD_K11p2.fds
$QFDS $DEBUG $QUEUE -p 6 -d $INDIR FM_Rack_K11p2.fds
$QFDS $DEBUG $QUEUE -p 8 -d $INDIR FM_Rack_K14.fds
$QFDS $DEBUG $QUEUE -p 4 -d $INDIR FM_Rack_2x4x3_FreeBurn_dx20cm.fds
$QFDS $DEBUG $QUEUE -p 4 -d $INDIR FM_Rack_2x4x3_FreeBurn_dx10cm.fds
$QFDS $DEBUG $QUEUE -p 8 -d $INDIR FM_Rack_2x4x3_FreeBurn_dx05cm.fds

echo FDS cases submitted
