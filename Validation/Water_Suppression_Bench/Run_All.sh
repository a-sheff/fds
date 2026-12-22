#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR FM_GroupA_CEP_Carton_Delam.fds
$QFDS $DEBUG $QUEUE -d $INDIR TierA1_PMMA_Wall_Wetting_IR.fds
$QFDS $DEBUG $QUEUE -d $INDIR TierA2_Cardboard_Quench_Front_IR.fds
$QFDS $DEBUG $QUEUE -d $INDIR TierA2_LWIR_Histogram_Panel.fds
$QFDS $DEBUG $QUEUE -d $INDIR TierA2_SS304_Quench_Front_IR.fds
$QFDS $DEBUG $QUEUE -d $INDIR TierA3_PMMA_CritFlux_25kW.fds

echo FDS cases submitted
