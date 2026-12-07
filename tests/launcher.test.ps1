$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$launcher = Join-Path $root 'run.ps1'
$powershell = (Get-Process -Id $PID).Path

function Assert-LauncherFailure($Result, $Pattern) {
    if ($Result.Code -ne 1 -or $Result.Output -notmatch $Pattern) {
        throw "Expected a launcher error matching '$Pattern'; got $($Result.Code): $($Result.Output)"
    }
}

function Invoke-LauncherCheck {
    $output = & $powershell -NoProfile -ExecutionPolicy Bypass -File $launcher -CheckOnly | Out-String
    @{ Code = $LASTEXITCODE; Output = $output }
}

$listeners = @()
try {
    foreach ($port in 5173, 8080) {
        $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port)
        $listener.Start()
        $listeners += $listener
    }
    $result = Invoke-LauncherCheck
    Assert-LauncherFailure $result '5173.*in use'
    Assert-LauncherFailure $result '8080.*in use'
    foreach ($listener in $listeners) {
        if (-not $listener.Server.IsBound) { throw 'Launcher touched an existing listener.' }
    }
} finally {
    foreach ($listener in $listeners) { $listener.Stop() }
}

$savedPath = $env:PATH
$savedJavaHome = $env:JAVA_HOME
try {
    $env:PATH = ''
    $env:JAVA_HOME = ''
    $result = Invoke-LauncherCheck
    Assert-LauncherFailure $result 'npm.cmd.*not found'
    Assert-LauncherFailure $result 'Java 17'
} finally {
    $env:PATH = $savedPath
    $env:JAVA_HOME = $savedJavaHome
}

Write-Host 'Launcher preflight tests passed.'

if (-not $env:JAVA_HOME -and -not (Get-Command java.exe -ErrorAction SilentlyContinue)) {
    Write-Host 'Skipping process-tree test; set JAVA_HOME to a JDK 17+ to run it.'
    exit 0
}

function Test-Listener([int]$Port) {
    $probe = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $Port)
    $probe.ExclusiveAddressUse = $true
    try { $probe.Start(); return $false }
    catch [Net.Sockets.SocketException] { return $true }
    finally { $probe.Stop() }
}

$scratch = Join-Path ([IO.Path]::GetTempPath()) "magic-conch-launcher-test $([guid]::NewGuid())"
$fixtures = Join-Path $PSScriptRoot 'launcher-fixtures'
$agent = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
$agent.Start()
$agentPort = $agent.LocalEndpoint.Port
$process = $null
$savedServerAddress = $env:SERVER_ADDRESS
$savedServerPort = $env:SERVER_PORT
try {
    foreach ($directory in 'frontend/node_modules/.bin', 'backend', 'bin') {
        New-Item -ItemType Directory -Path (Join-Path $scratch $directory) -Force | Out-Null
    }
    Copy-Item -LiteralPath $launcher -Destination $scratch
    Copy-Item -LiteralPath (Join-Path $fixtures 'npm.cmd') -Destination (Join-Path $scratch 'bin')
    Copy-Item -LiteralPath (Join-Path $fixtures 'listener.ps1') -Destination (Join-Path $scratch 'bin')
    Copy-Item -LiteralPath (Join-Path $fixtures 'mvnw.cmd') -Destination (Join-Path $scratch 'backend')
    New-Item -ItemType File -Path (Join-Path $scratch 'frontend/node_modules/.bin/vite.cmd') | Out-Null
    New-Item -ItemType File -Path (Join-Path $scratch 'backend/.env') | Out-Null
    $env:PATH = "$(Join-Path $scratch 'bin');$savedPath"
    $env:SERVER_ADDRESS = '0.0.0.0'
    $env:SERVER_PORT = '18080'
    $log = Join-Path $scratch 'stdout.log'
    $stderr = Join-Path $scratch 'stderr.log'
    $process = Start-Process -FilePath $powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $scratch 'run.ps1')`"" -PassThru -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $stderr
    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    while (-not $process.HasExited -and [DateTime]::UtcNow -lt $deadline) {
        $logs = Get-Content $log -Raw
        if ($logs -match 'fixture listening 5173' -and $logs -match 'fixture listening 8080' -and
            (Get-Content $stderr -Raw) -match 'fixture stderr 8080') { break }
        Start-Sleep -Milliseconds 100
    }
    if ($process.HasExited -or -not (Test-Listener 5173) -or -not (Test-Listener 8080)) {
        throw "Both launcher-owned listeners did not start. stdout: $(Get-Content $log -Raw) stderr: $(Get-Content $stderr -Raw)"
    }
    $process.Kill()
    if (-not $process.WaitForExit(5000)) { throw 'Launcher process did not exit.' }
    $deadline = [DateTime]::UtcNow.AddSeconds(5)
    while ((Test-Listener 5173) -or (Test-Listener 8080)) {
        if ([DateTime]::UtcNow -ge $deadline) { throw 'Stopping launcher left a descendant listening.' }
        Start-Sleep -Milliseconds 100
    }
    if (-not (Test-Listener $agentPort)) { throw 'Stopping launcher affected an independent listener.' }
    if ((Get-Content $log -Raw) -notmatch 'fixture listening 5173' -or
        (Get-Content $log -Raw) -notmatch 'fixture listening 8080') { throw 'A service log was not forwarded.' }
    if ((Get-Content $stderr -Raw) -notmatch 'fixture stderr 8080') { throw 'A service stderr log was not forwarded.' }
    Write-Host 'Launcher process-tree stop test passed.'
} finally {
    $env:SERVER_ADDRESS = $savedServerAddress
    $env:SERVER_PORT = $savedServerPort
    $env:PATH = $savedPath
    if ($process -and -not $process.HasExited) { $process.Kill(); $process.WaitForExit() }
    $agent.Stop()
    # Remove only files and directories set up by this test, children first.
    foreach ($item in 'stdout.log', 'stderr.log', 'run.ps1', 'bin/npm.cmd', 'bin/listener.ps1',
        'backend/mvnw.cmd', 'backend/.env', 'frontend/node_modules/.bin/vite.cmd',
        'frontend/node_modules/.bin', 'frontend/node_modules', 'frontend', 'bin', 'backend') {
        $target = Join-Path $scratch $item
        if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Force }
    }
    if (Test-Path -LiteralPath $scratch) { Remove-Item -LiteralPath $scratch }
}
