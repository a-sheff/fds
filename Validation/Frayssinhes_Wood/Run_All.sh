#!/bin/bash

export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR Frayssinhes_Ortho_Wood.fds

echo FDS cases submitted
