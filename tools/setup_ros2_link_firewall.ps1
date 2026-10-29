$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskLog = Join-Path $taskRoot '.cache\ros2_link\firewall.json'
try {
    $taskRuleName = 'VLM-ROS2-Jazzy-D61-Jetson'
    $taskAdapter = Get-NetIPAddress -AddressFamily IPv4 -IPAddress '192.168.0.15'
    if (-not (Get-NetFirewallRule -Name $taskRuleName -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -Name $taskRuleName -DisplayName 'VLM ROS2 Jazzy domain 61 from Jetson' -Direction Inbound -Action Allow -Protocol UDP -LocalPort '22650-22859' -RemoteAddress '192.168.0.26' -InterfaceAlias $taskAdapter.InterfaceAlias -Profile Any | Out-Null
    }
    if (-not (Get-NetFirewallHyperVRule -Name $taskRuleName -ErrorAction SilentlyContinue)) {
        New-NetFirewallHyperVRule -Name $taskRuleName -DisplayName 'VLM ROS2 Jazzy domain 61 from Jetson' -Direction Inbound -Action Allow -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol UDP -LocalPorts '22650-22859' -RemoteAddresses '192.168.0.26' | Out-Null
    }
    @{success=$true; name=$taskRuleName; peer='192.168.0.26'; udp_ports='22650-22859'; domain=61} | ConvertTo-Json | Set-Content -LiteralPath $taskLog -Encoding utf8
} catch {
    @{success=$false; error=$_.Exception.Message} | ConvertTo-Json | Set-Content -LiteralPath $taskLog -Encoding utf8
    exit 1
}
