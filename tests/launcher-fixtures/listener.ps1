param([int]$Port)
$ErrorActionPreference = 'Stop'
if ($Port -eq 8080 -and ($env:SERVER_ADDRESS -ne '127.0.0.1' -or $env:SERVER_PORT -ne '8080')) {
    throw "Unexpected backend binding: SERVER_ADDRESS=$env:SERVER_ADDRESS SERVER_PORT=$env:SERVER_PORT"
}
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $Port)
$listener.Start()
Write-Host "fixture listening $Port"
[Console]::Error.WriteLine("fixture stderr $Port")
while ($true) { Start-Sleep -Seconds 1 }
