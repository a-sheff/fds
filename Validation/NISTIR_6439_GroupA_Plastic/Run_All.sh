#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -p 2 -d $INDIR NISTIR_6439_SingleBox_FreeBurn.fds
$QFDS $DEBUG $QUEUE -p 4 -d $INDIR NISTIR_6439_Test_01_FreeBurn.fds
$QFDS $DEBUG $QUEUE -d $INDIR NISTIR_6439_Test_01_FreeBurn_dx15cm.fds
$QFDS $DEBUG $QUEUE -d $INDIR NISTIR_6439_Test_01_FreeBurn_dx7p5cm.fds
$QFDS $DEBUG $QUEUE -p 4 -d $INDIR NISTIR_6439_Test_01_FreeBurn_dx2p5cm.fds
$QFDS $DEBUG $QUEUE -p 4 -d $INDIR NISTIR_6439_Test_03_HighFlux.fds
$QFDS $DEBUG $QUEUE -p 4 -d $INDIR NISTIR_6439_Test_18_LowFlux.fds

echo FDS cases submitted
