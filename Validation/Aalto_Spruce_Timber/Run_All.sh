#!/bin/bash

export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR Aalto_Spruce_Cone_35.fds
$QFDS $DEBUG $QUEUE -d $INDIR Aalto_Spruce_Cone_50.fds
$QFDS $DEBUG $QUEUE -p 2 -d $INDIR Aalto_Spruce_Roomcorner_M12.fds

echo FDS cases submitted
