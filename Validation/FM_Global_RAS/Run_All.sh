#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR FM_RAS_FPA_Link.fds
$QFDS $DEBUG $QUEUE -d $INDIR FM_RAS_GlassBulb_Panel.fds
$QFDS $DEBUG $QUEUE -p 2 -d $INDIR FM_RAS_Pool_Phase3.fds

echo FDS cases submitted
