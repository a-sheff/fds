#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -p 2 -d $INDIR ULRI_FSRI_Phase1_Exp1_34Lpm.fds
$QFDS $DEBUG $QUEUE -p 2 -d $INDIR ULRI_FSRI_Phase1_Exp2_23Lpm_Center.fds
$QFDS $DEBUG $QUEUE -p 2 -d $INDIR ULRI_FSRI_Phase1_Exp3_11Lpm_Center.fds
$QFDS $DEBUG $QUEUE -p 2 -d $INDIR ULRI_FSRI_Phase1_Exp4_23Lpm_Offset1m.fds

echo FDS cases submitted
