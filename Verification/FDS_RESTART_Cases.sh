#!/bin/bash

$QFDS -p 4 -d Restart device_restart_b.fds
$QFDS -d Restart restart_test1b.fds
$QFDS -d Restart geom_restart_b.fds
$QFDS -d Restart geom_ls_restart_b.fds
$QFDS -d Restart clocks_restart_b.fds
$QFDS -p 4 -d Restart restart_ulmat_b.fds
$QFDS -p 8 -d Restart csvf_restart_b.fds
$QFDS -p 4 -d Restart poiseuille_pid_force_restart_b.fds
$QFDS -p 2 -d Restart restart_hidden_obst_vent_b.fds
$QFDS -p 2 -d Restart restart_ht3d_biot_runaway_b.fds
$QFDS -p 2 -d Restart geom_ht3d_ctrl_restart_b.fds
$QFDS -p 2 -d Restart geom_ht3d_fea_restart_b.fds
$QFDS -d HVAC hvac_relief_damper_stall_b.fds
$QFDS -p 2 -d Radiation rad_qmc_rot_mpi_b.fds
$QFDS -p 2 -d Species fed_iso13571_mpi_restart_b.fds
