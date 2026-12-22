#!/bin/bash

# This script runs a set of Validation Cases on a Linux machine with a batch queuing system.
# See the file Validation/Common_Run_All.sh for more information.
export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR MaCFP4_Wood_Gasif_N2_50kW.fds
$QFDS $DEBUG $QUEUE -d $INDIR MaCFP4_Wood_TGA_N2_10Kmin.fds

echo FDS cases submitted
