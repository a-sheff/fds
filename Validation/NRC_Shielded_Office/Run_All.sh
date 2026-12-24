#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -p 2 -d $INDIR NRC_Shielded_Office_Test_30.fds
$QFDS $DEBUG $QUEUE -p 2 -d $INDIR NRC_Exposed_Sofa_NISTIR_4833.fds
$QFDS $DEBUG $QUEUE -d $INDIR NRC_Shelf_4Box.fds
$QFDS $DEBUG $QUEUE -p 2 -d $INDIR NRC_Shelf_8Box.fds
$QFDS $DEBUG $QUEUE -d $INDIR NRC_Shelf_8Box_dx10cm.fds
$QFDS $DEBUG $QUEUE -p 4 -d $INDIR NRC_Shelf_8Box_dx2p5cm.fds
$QFDS $DEBUG $QUEUE -p 2 -d $INDIR NRC_Shelf_12Box.fds

echo FDS cases submitted
