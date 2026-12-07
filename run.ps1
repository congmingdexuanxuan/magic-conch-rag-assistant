[CmdletBinding()]
param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$frontend = Join-Path $PSScriptRoot 'frontend'
$backend = Join-Path $PSScriptRoot 'backend'

function Test-PortOccupied([int]$Port) {
    # Check IPv4 and IPv6; Java may bind a wildcard dual-stack listener.
    foreach ($address in [Net.IPAddress]::Loopback, [Net.IPAddress]::IPv6Loopback) {
        if ($address.AddressFamily -eq [Net.Sockets.AddressFamily]::InterNetworkV6 -and -not [Net.Sockets.Socket]::OSSupportsIPv6) { continue }
        $listener = [Net.Sockets.TcpListener]::new($address, $Port)
        try {
            $listener.ExclusiveAddressUse = $true
            $listener.Start()
        } catch [Net.Sockets.SocketException] {
            return $true
        } finally {
            $listener.Stop()
        }
    }
    return $false
}

function Test-AgentListening {
    foreach ($address in [Net.IPAddress]::Loopback, [Net.IPAddress]::IPv6Loopback) {
        $client = [Net.Sockets.TcpClient]::new($address.AddressFamily)
        try {
            if ($client.ConnectAsync($address, 8000).Wait(250) -and $client.Connected) { return $true }
        } catch {
            # The Agent is optional at startup.
        } finally {
            $client.Dispose()
        }
    }
    return $false
}

$issues = @()
foreach ($service in @{ Name = 'Frontend'; Port = 5173 }, @{ Name = 'Backend'; Port = 8080 }) {
    if (Test-PortOccupied $service.Port) {
        $issues += "$($service.Name) port $($service.Port) is in use or cannot be bound. Free it before running again."
    }
}

$npm = Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $npm) { $issues += 'npm.cmd not found. Install Node.js with npm and restart IDEA.' }
if (-not (Get-Command node.exe -CommandType Application -ErrorAction SilentlyContinue)) {
    $issues += 'node.exe not found. Add Node.js to PATH and restart IDEA.'
}
if (-not (Test-Path -LiteralPath (Join-Path $frontend 'node_modules/.bin/vite.cmd') -PathType Leaf)) {
    $issues += 'Frontend dependencies missing. Run npm ci in frontend before launching.'
}
if (-not (Test-Path -LiteralPath (Join-Path $backend 'mvnw.cmd') -PathType Leaf)) {
    $issues += 'Backend Maven Wrapper missing: backend/mvnw.cmd.'
}

$java = if ($env:JAVA_HOME) {
    Join-Path $env:JAVA_HOME 'bin/java.exe'
} else {
    (Get-Command java.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
}
$javaVersion = if ($java -and (Test-Path -LiteralPath $java -PathType Leaf)) {
    # java -version writes to stderr even on success.
    $ErrorActionPreference = 'Continue'
    try { & $java -version 2>&1 | Out-String } finally { $ErrorActionPreference = 'Stop' }
}
if ([string]$javaVersion -notmatch 'version\s+"(\d+)' -or [int]$Matches[1] -lt 17) {
    $issues += 'Java 17 or newer (JDK) is required. Set JAVA_HOME or add the JDK bin directory to PATH.'
}

$missingDbEnv = @('DB_URL', 'DB_USERNAME', 'DB_PASSWORD' | Where-Object {
    -not [Environment]::GetEnvironmentVariable($_)
})
if (-not (Test-Path -LiteralPath (Join-Path $backend '.env') -PathType Leaf) -and $missingDbEnv.Count) {
    $issues += 'Database configuration missing. Set DB_URL, DB_USERNAME and DB_PASSWORD or configure backend/.env; start MySQL separately.'
}
if (-not (Test-AgentListening)) {
    Write-Warning 'Python Agent port 8000 is not listening. Start it separately for chat; frontend and backend can still launch.'
}
if ($issues.Count) {
    foreach ($issue in $issues) { Write-Host "ERROR: $issue" -ForegroundColor Red }
    exit 1
}
if ($CheckOnly) {
    Write-Host 'Frontend and backend preflight passed.'
    exit 0
}

# Attach the launcher itself before spawning anything so children enter the
# job atomically. The non-inheritable handle lives until this host exits,
# including when IDEA forcibly terminates it (PowerShell finally may not run).
Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class WorkbenchProcessJob {
    [StructLayout(LayoutKind.Sequential)]
    private struct BasicLimits {
        public long PerProcessUserTimeLimit, PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass, SchedulingClass;
    }
    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedLimits {
        public BasicLimits Basic;
        public ulong ReadCount, WriteCount, OtherCount, ReadBytes, WriteBytes, OtherBytes;
        public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemory, PeakJobMemory;
    }
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr CreateJobObject(IntPtr attributes, IntPtr name);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetInformationJobObject(IntPtr job, int kind, ref ExtendedLimits data, uint size);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll")]
    private static extern bool CloseHandle(IntPtr handle);

    public static void OwnDescendants() {
        IntPtr job = CreateJobObject(IntPtr.Zero, IntPtr.Zero);
        if (job == IntPtr.Zero) throw new Win32Exception();
        var limits = new ExtendedLimits();
        limits.Basic.LimitFlags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (!SetInformationJobObject(job, 9, ref limits, (uint)Marshal.SizeOf(typeof(ExtendedLimits))) ||
            !AssignProcessToJobObject(job, GetCurrentProcess())) {
            var failure = new Win32Exception();
            CloseHandle(job);
            throw failure;
        }
    }

    public static System.Diagnostics.Process Start(System.Diagnostics.ProcessStartInfo start) {
        start.RedirectStandardOutput = true;
        start.RedirectStandardError = true;
        var process = new System.Diagnostics.Process { StartInfo = start };
        process.OutputDataReceived += (sender, args) => { if (args.Data != null) Console.Out.WriteLine(args.Data); };
        process.ErrorDataReceived += (sender, args) => { if (args.Data != null) Console.Error.WriteLine(args.Data); };
        process.Start();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        return process;
    }
}
'@
try {
    [WorkbenchProcessJob]::OwnDescendants()
} catch {
    Write-Host "ERROR: Cannot isolate the launcher process tree: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host 'Starting frontend: http://127.0.0.1:5173'
Write-Host 'Starting backend:  http://127.0.0.1:8080'
Write-Host 'Press Ctrl+C (or Stop in IDEA) to stop only this run.'
function Start-WorkbenchService([string]$Directory, [string]$CommandLine, [switch]$LocalBackend) {
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = $env:ComSpec
    $start.Arguments = $CommandLine
    $start.WorkingDirectory = $Directory
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    if ($LocalBackend) {
        $start.EnvironmentVariables['SERVER_ADDRESS'] = '127.0.0.1'
        $start.EnvironmentVariables['SERVER_PORT'] = '8080'
    }
    [WorkbenchProcessJob]::Start($start)
}
try {
    $vue = Start-WorkbenchService $frontend "/d /s /c `"`"$($npm.Source)`" run dev -- --host 127.0.0.1 --port 5173 --strictPort`""
    $spring = Start-WorkbenchService $backend '/d /c mvnw.cmd spring-boot:run' -LocalBackend
    while (-not $vue.HasExited -and -not $spring.HasExited) { Start-Sleep -Milliseconds 250 }
    $stopped = if ($vue.HasExited) { "Frontend (exit $($vue.ExitCode))" } else { "Backend (exit $($spring.ExitCode))" }
    Write-Host "ERROR: $stopped stopped. Check the logs above; the other service will stop with this run." -ForegroundColor Red
    exit 1
} catch {
    Write-Host "ERROR: Could not run both services: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
