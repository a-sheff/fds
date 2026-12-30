#!/bin/bash

export SVNROOT=`pwd`/../..
source $SVNROOT/Validation/Common_Run_All.sh

$QFDS $DEBUG $QUEUE -d $INDIR Park_Sphere_688K.fds
$QFDS $DEBUG $QUEUE -d $INDIR Park_Sphere_783K.fds
$QFDS $DEBUG $QUEUE -d $INDIR Park_Sphere_879K.fds

echo FDS cases submitted
