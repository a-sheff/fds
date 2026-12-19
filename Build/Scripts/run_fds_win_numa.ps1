<#
.SYNOPSIS
    NUMA-aware Windows hybrid MPI + OpenMP launcher for FDS on AMD Threadripper / EPYC / Intel Xeon / hybrid Core CPUs.
.DESCRIPTION
    Queries host physical cores and logical processors via Win32_Processor, detects
    multi-Processor-Group (>64 logical CPU) hosts and worker oversubscription, and
    configures Intel Fortran buffered I/O (FORT_BUFFERED=true), OpenMP thread placement,
    optional physical P-core pinning (-PinPCores), and Intel MPI / MS-MPI rank pinning.
.EXAMPLE
    .\run_fds_win_numa.ps1 -FdsExe .\fds_impi_intel_win_openmp.exe -InputFile case.fds -Ranks 8 -Threads 4
.EXAMPLE
    .\run_fds_win_numa.ps1 -FdsExe .\fds_impi_intel_win_openmp.exe -InputFile case.fds -Ranks 4 -Threads 2 -PinPCores
#>
param(
    [Parameter(Mandatory=$true)][string]$FdsExe,
    [Parameter(Mandatory=$true)][string]$InputFile,
    [int]$Ranks = 4,
    [int]$Threads = 2,
    [ValidateSet("intel", "msmpi")][string]$MpiStack = "intel",
    [ValidateSet("close", "spread")][string]$OmpBind = "close",
    [switch]$UseLargePages,
    [switch]$PinPCores
)

$ErrorActionPreference = "Stop"

# Query physical core and logical processor counts across all sockets
$PhysicalCores = 0
$LogicalProcs  = 0
try {
    $cpus = @(Get-CimInstance -ClassName Win32_Processor -ErrorAction Stop)
    foreach ($cpu in $cpus) {
        $PhysicalCores += [int]$cpu.NumberOfCores
        $LogicalProcs  += [int]$cpu.NumberOfLogicalProcessors
    }
} catch {
    $LogicalProcs  = [int][Environment]::ProcessorCount
    $PhysicalCores = $LogicalProcs
}
if ($PhysicalCores -le 0) { $PhysicalCores = [Math]::Max(1, $LogicalProcs) }
if ($LogicalProcs -le 0)  { $LogicalProcs  = $PhysicalCores }

$ProcGroups   = [Math]::Max(1, [int][Math]::Ceiling($LogicalProcs / 64.0))
$TotalWorkers = $Ranks * $Threads

Write-Host "[FDS Win NUMA] Host Topology: $PhysicalCores physical cores, $LogicalProcs logical CPUs ($ProcGroups Processor Group(s)); Requested: $TotalWorkers workers ($Ranks ranks x $Threads threads)"

# Buffered sequential I/O on NTFS (massive speedup for .sf/.bf/.s3d/.q/.prt5)
$env:FORT_BUFFERED = "true"
$env:OMP_NUM_THREADS = "$Threads"
$env:OMP_PLACES = "cores"
$env:OMP_PROC_BIND = $OmpBind
$env:OMP_STACKSIZE = "128M"
$env:KMP_BLOCKTIME = "200"

$SetKmpScatter = $false

if ($PinPCores) {
    $env:FDS_PIN_PCORES = "1"
    $env:KMP_AFFINITY = "scatter,granularity=fine"
    $SetKmpScatter = $true
    Write-Host "[FDS Win NUMA] P-core pinning enabled: FDS_PIN_PCORES=1, KMP_AFFINITY=scatter,granularity=fine"
}

if ($LogicalProcs -gt 64) {
    $env:KMP_AFFINITY = "scatter,granularity=fine"
    $SetKmpScatter = $true
    Write-Host "[FDS Win NUMA] >64 logical CPUs detected ($LogicalProcs across $ProcGroups Processor Groups): passing KMP_AFFINITY=scatter,granularity=fine so OpenMP/MPI threads span all Windows Processor Groups."
}

$IsOversubscribed = ($TotalWorkers -gt $PhysicalCores)
if ($IsOversubscribed) {
    Write-Warning "[FDS Win NUMA] Oversubscription detected: $TotalWorkers workers ($Ranks ranks x $Threads threads) > $PhysicalCores physical cores. For best scaling, keep Ranks * Threads <= $PhysicalCores physical cores."
    if ($MpiStack -eq "intel") {
        $env:I_MPI_WAIT_MODE = "1"
        Write-Warning "[FDS Win NUMA] Automatically enabling I_MPI_WAIT_MODE=1 for Intel MPI to avoid the 4x-6.4x busy-wait spin cliff (#8445)."
    }
}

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

    $mpiArgs = @(
        "-n", "$Ranks",
        "-genv", "I_MPI_PIN=1",
        "-genv", "I_MPI_PIN_DOMAIN=omp",
        "-genv", "I_MPI_PIN_ORDER=compact",
        "-genv", "I_MPI_FABRICS=shm",
        "-genv", "OMP_NUM_THREADS=$Threads",
        "-genv", "OMP_PLACES=cores",
        "-genv", "OMP_PROC_BIND=$OmpBind",
        "-genv", "FORT_BUFFERED=true"
    )
    if ($UseLargePages) {
        $mpiArgs += @("-genv", "I_MPI_USE_HUGEPAGES=1")
    }
    if ($PinPCores) {
        $mpiArgs += @("-genv", "FDS_PIN_PCORES=1")
    }
    if ($SetKmpScatter) {
        $mpiArgs += @("-genv", "KMP_AFFINITY=scatter,granularity=fine")
    }
    if ($IsOversubscribed) {
        $mpiArgs += @("-genv", "I_MPI_WAIT_MODE=1")
    }
    $mpiArgs += @($FdsExe, $InputFile)

    Write-Host "[FDS Win NUMA] Intel MPI: Ranks=$Ranks Threads=$Threads OMP_PROC_BIND=$OmpBind FORT_BUFFERED=true PinPCores=$PinPCores Oversubscribed=$IsOversubscribed"
    & mpiexec @mpiArgs
} else {
    $mpiArgs = @("-n", "$Ranks", "-affinity", "-affinity_layout", "Spread")
    if ($PinPCores) {
        $mpiArgs += @("-env", "FDS_PIN_PCORES", "1")
    }
    if ($SetKmpScatter) {
        $mpiArgs += @("-env", "KMP_AFFINITY", "scatter,granularity=fine")
    }
    $mpiArgs += @($FdsExe, $InputFile)

    Write-Host "[FDS Win NUMA] MS-MPI: Ranks=$Ranks Threads=$Threads OMP_PROC_BIND=$OmpBind FORT_BUFFERED=true PinPCores=$PinPCores Oversubscribed=$IsOversubscribed"
    & mpiexec @mpiArgs
}

exit $LASTEXITCODE
