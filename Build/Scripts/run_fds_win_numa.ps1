<#
.SYNOPSIS
    NUMA-aware Windows hybrid MPI + OpenMP launcher for FDS on AMD Threadripper / EPYC / Intel Xeon.
.DESCRIPTION
    Configures Intel Fortran buffered I/O (FORT_BUFFERED=true), OpenMP thread placement
    (OMP_PLACES=cores, OMP_PROC_BIND=close/spread), and MPI rank pinning for either Intel MPI
    (I_MPI_PIN_DOMAIN=omp — preferred for multi-CCD Threadripper) or MS-MPI.
.EXAMPLE
    .\run_fds_win_numa.ps1 -FdsExe .\fds_impi_intel_win_openmp.exe -InputFile case.fds -Ranks 8 -Threads 4
#>
param(
    [Parameter(Mandatory=$true)][string]$FdsExe,
    [Parameter(Mandatory=$true)][string]$InputFile,
    [int]$Ranks = 4,
    [int]$Threads = 2,
    [ValidateSet("intel", "msmpi")][string]$MpiStack = "intel",
    [ValidateSet("close", "spread")][string]$OmpBind = "close",
    [switch]$UseLargePages
)

$ErrorActionPreference = "Stop"

# Buffered sequential I/O on NTFS (massive speedup for .sf/.bf/.s3d/.q/.prt5)
$env:FORT_BUFFERED = "true"
$env:OMP_NUM_THREADS = "$Threads"
$env:OMP_PLACES = "cores"
$env:OMP_PROC_BIND = $OmpBind
$env:OMP_STACKSIZE = "128M"
$env:KMP_BLOCKTIME = "200"

if ($UseLargePages) {
    # Requires Windows user right: "Lock pages in memory" (SeLockMemoryPrivilege)
    $env:I_MPI_USE_HUGEPAGES = "1"
}

if ($MpiStack -eq "intel") {
    # Pin each MPI rank to a disjoint core domain sized for OMP_NUM_THREADS
    # On multi-CCD AMD Threadripper (NPS4): choose Ranks = multiple of CCD count
    # and Threads = cores_per_CCD / ranks_per_CCD with -OmpBind close.
    $env:I_MPI_PIN = "1"
    $env:I_MPI_PIN_DOMAIN = "omp"
    $env:I_MPI_PIN_ORDER = "compact"
    $env:I_MPI_FABRICS = "shm"

    Write-Host "[FDS Win NUMA] Intel MPI: Ranks=$Ranks Threads=$Threads OMP_PROC_BIND=$OmpBind FORT_BUFFERED=true"
    & mpiexec -n $Ranks `
        -genv I_MPI_PIN=1 `
        -genv I_MPI_PIN_DOMAIN=omp `
        -genv I_MPI_PIN_ORDER=compact `
        -genv OMP_NUM_THREADS=$Threads `
        -genv OMP_PLACES=cores `
        -genv OMP_PROC_BIND=$OmpBind `
        -genv FORT_BUFFERED=true `
        $FdsExe $InputFile
} else {
    Write-Host "[FDS Win NUMA] MS-MPI: Ranks=$Ranks Threads=$Threads OMP_PROC_BIND=$OmpBind FORT_BUFFERED=true"
    & mpiexec -n $Ranks -affinity -affinity_layout Spread $FdsExe $InputFile
}

exit $LASTEXITCODE
