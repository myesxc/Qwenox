param(
    [switch]$Check,
    [string]$Root = $PSScriptRoot,
    [string]$ConfigFile = ''
)
$ErrorActionPreference = 'Stop'
$Root = [IO.Path]::GetFullPath($Root)
if (-not $ConfigFile) { $ConfigFile = Join-Path $Root 'service.conf' }
$ConfigFile = [IO.Path]::GetFullPath($ConfigFile)
$confLines = Get-Content -LiteralPath $ConfigFile -Encoding UTF8

function Read-Setting([string]$name, [string]$fallback) {
    $overrideValue = [Environment]::GetEnvironmentVariable($name, 'Process')
    if ($overrideValue) { return $overrideValue }
    $value = $fallback
    foreach ($line in $confLines) {
        $entry = [regex]::Match($line, '^\s*' + [regex]::Escape($name) + '\s*=\s*(.*?)\s*$')
        if (-not $entry.Success) { continue }
        $rhs = $entry.Groups[1].Value
        if ($rhs.Length -ge 2 -and ($rhs[0] -eq '"' -or $rhs[0] -eq "'") -and $rhs[0] -eq $rhs[$rhs.Length - 1]) {
            $rhs = $rhs.Substring(1, $rhs.Length - 2)
        }
        $pattern = '^\$\{' + [regex]::Escape($name) + '(?::)?-(.*)\}$'
        $defaultEntry = [regex]::Match($rhs, $pattern)
        $value = if ($defaultEntry.Success) { $defaultEntry.Groups[1].Value } else { $rhs }
    }
    return $value
}

$capacity = Read-Setting 'MAX_CONTEXT' '262144'
$kvType = Read-Setting 'KV_TYPE' 'bf16'
$prefillChunk = Read-Setting 'PREFILL_CHUNK' '0'
$ropeFactor = Read-Setting 'ROPE_FACTOR' '1'
switch ($capacity) {
    '524288' {
        $expectedKvType = 'bf16'
        $expectedRopeFactor = '2'
    }
    '1048576' {
        $expectedKvType = 'q8'
        $expectedRopeFactor = '4'
    }
    default {
        throw '这个性能配置入口支持 524288/BF16 或 1048576/Q8，请检查 service.conf。'
    }
}
if ((Read-Setting 'PARALLEL' '1') -ne '1') {
    throw '这个性能配置入口要求单路并发，请检查 service.conf。'
}
if ($kvType -ne $expectedKvType -or (Read-Setting 'KV_PAGED' '1') -ne '1') {
    throw ('这个上下文配置要求 ' + $expectedKvType + ' 和分页 KV，请检查 service.conf。')
}
if ((Read-Setting 'KV_POOL_TOKENS' '0') -notin @('0', $capacity)) {
    throw ('这个性能配置入口要求 ' + $capacity + ' 的 KV 池，请检查 service.conf。')
}
if ($ropeFactor -ne $expectedRopeFactor -or (Read-Setting 'ROPE_ORIGINAL_CTX' '262144') -ne '262144') {
    throw ('这个上下文配置要求 YaRN factor=' + $expectedRopeFactor + ' 和原生上下文 262144，请检查 service.conf。')
}
if ($capacity -eq '1048576' -and $prefillChunk -ne '4096') {
    throw '实测的 1M/Q8 配置要求 4096 分段，请检查 service.conf。'
}

$defaults = [ordered]@{
    DECODE_PF = '0'
    DECODE_PF_BLOCKS = '16'
    SE_PAR = '0'
    SE_PAR_V = '1'
    DRAFTER = 'chain'
    SPEC_CONF = '0.9'
    GREEDY_CONF = '0.65'
    SAMPLED_GATE = '0.82,0.90'
    PREFILL_RESUME = '1'
    PREFILL_RESUME_STEP = '65536'
    PREFILL_RESUME_MS = '60000'
    RCKPT_RESUME_MIN = '65536'
    DRAFT_VOCAB_FILE = 'D:/llama/gfx1151-engine/models/qwen38-draft-vocab-qdv1.bin'
    QDV1 = '1'
    QDV1_DTYPE = 'q4'
    QDV1_SAMPLE = '0'
    VGRAPH = '1'
    INDEX_POS_FAST = '1'
    GDN_STEP_OLD = '0'
    MOE_I4R_ARITH = '1'
    GDN_PREP_FUSE = '1'
    QSA_VERIFY_SPLIT = '0'
    UNIFIED_GRAPH = '1'
    GDN_STEP_GN = '1'
    QSA_FUSE = '1'
    HCF_MOE_POST = '1'
    PLE_MAP = '1'
    WIN_PLE_PREFETCH = '1'
    WIN_PLE_WSEX = '1'
    NGRAM_SNAP = '1'
    NGRAM_VGRAPH = '1'
    GDN_VERIFY_GN = '1'
    INDEX_BATCH_FAST = '1'
    VGRAPH_UNI = '1'
    VGRAPH_PLE_ZC = '1'
    MTP_GRAPH = '1'
    Q8_PREFILL_RATIO = '72'
    CKPT_MIN_GAP = '64'
    WIN_POWER_BOOST = '1'
    PLE_MAP_WSEX = '1'
    LT_COARSE = '1'
    LT_PREWARM = '1'
    SMS_TOPK1_FAST = '1'
    KVSNAP_WRITERS = '4'
    INDEX_PREFILL_ZG = '1'
    SMS_TOPKB_FAST = '1'
    INDEX_V9_F16 = '1'
}
$engineEnvironment = [ordered]@{}
foreach ($entry in $defaults.GetEnumerator()) {
    $value = Read-Setting $entry.Key $entry.Value
    switch ($entry.Key) {
        { $_ -in 'DECODE_PF', 'SE_PAR', 'SE_PAR_V', 'PREFILL_RESUME', 'QDV1', 'QDV1_SAMPLE', 'VGRAPH', 'INDEX_POS_FAST', 'GDN_STEP_OLD', 'MOE_I4R_ARITH', 'GDN_PREP_FUSE', 'UNIFIED_GRAPH', 'GDN_STEP_GN', 'QSA_FUSE', 'HCF_MOE_POST', 'PLE_MAP', 'WIN_PLE_PREFETCH', 'WIN_PLE_WSEX', 'NGRAM_SNAP', 'NGRAM_VGRAPH', 'GDN_VERIFY_GN', 'INDEX_BATCH_FAST', 'VGRAPH_UNI', 'VGRAPH_PLE_ZC', 'MTP_GRAPH', 'WIN_POWER_BOOST', 'PLE_MAP_WSEX', 'LT_COARSE', 'LT_PREWARM', 'SMS_TOPK1_FAST', 'INDEX_PREFILL_ZG', 'SMS_TOPKB_FAST', 'INDEX_V9_F16' } {
            if ($value -notmatch '^[01]$') { throw ($entry.Key + ' 必须为 0 或 1。') }
        }
        'QDV1_DTYPE' {
            if ($value -notin 'q4', 'q4cp', 'q8', 'q8g32') { throw 'QDV1_DTYPE 必须为 q4 或 q8。' }
        }
        'QSA_VERIFY_SPLIT' {
            if ($value -notin '0', '1', '2', '4', '8', 'auto') { throw 'QSA_VERIFY_SPLIT 必须为 0、1、2、4、8 或 auto。' }
        }
        'DRAFT_VOCAB_FILE' {
            if ($value -and -not (Test-Path -LiteralPath $value)) { throw ('找不到 DRAFT_VOCAB_FILE: ' + $value) }
        }
        { $_ -in 'PREFILL_RESUME_STEP', 'PREFILL_RESUME_MS', 'RCKPT_RESUME_MIN', 'Q8_PREFILL_RATIO', 'CKPT_MIN_GAP' } {
            if ($value -notmatch '^[0-9]+$' -or [uint64]$value -gt [int]::MaxValue) {
                throw ($entry.Key + ' 必须为 0 到 2147483647 的整数。')
            }
        }
        'KVSNAP_WRITERS' {
            if ($value -notmatch '^[1-9][0-9]*$' -or [int64]$value -gt 16) { throw 'KVSNAP_WRITERS 必须为 1 到 16。' }
        }
        'DECODE_PF_BLOCKS' {
            if ($value -notmatch '^[1-9][0-9]*$' -or [int64]$value -gt 128) { throw 'DECODE_PF_BLOCKS 必须为 1 到 128。' }
        }
        'DRAFTER' {
            if ($value -notin 'chain', 'serial', 'mtp') { throw 'DRAFTER 必须为 chain、serial 或 mtp。' }
        }
        { $_ -in 'SPEC_CONF', 'GREEDY_CONF' } {
            if ($value -notmatch '^(0(\.[0-9]+)?|1(\.0+)?)$') { throw ($entry.Key + ' 必须在 0 到 1 之间。') }
        }
        'SAMPLED_GATE' {
            if ($value -ne 'cost') {
                foreach ($threshold in $value.Split(',')) {
                    if ($threshold -notmatch '^(0(\.[0-9]+)?|1(\.0+)?)$') { throw 'SAMPLED_GATE 必须是 0 到 1 的阈值、两个阈值或 cost。' }
                }
                if ($value.Split(',').Count -gt 2) { throw 'SAMPLED_GATE 最多两个阈值。' }
            }
        }
    }
    $engineEnvironment['QWENOX_' + $entry.Key] = $value
}

$launcherPath = Join-Path $Root 'start_win.exe'
$apiPath = Join-Path $Root 'build\qwenox-win.exe'
if (-not (Test-Path -LiteralPath $launcherPath) -or -not (Test-Path -LiteralPath $apiPath)) {
    throw '找不到 B 的现有启动器或服务文件。'
}
$runningApis = @(Get-Process -Name 'qwenox-win' -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $apiPath })
if ($Check) {
    [ordered]@{
        capacity_tokens = [int]$capacity
        kv_type = $kvType
        prefill_chunk_tokens = [int]$prefillChunk
        yarn_factor = $ropeFactor
        disk_kv_cache_max_gib = Read-Setting 'KVSNAP_MAX_GB' '20'
        mtp_gamma = Read-Setting 'MTP_GAMMA' '0'
        configuration = $ConfigFile
        original_launcher = $launcherPath
        api_target = $apiPath
        existing_api_running = ($runningApis.Count -gt 0)
        engine_environment = $engineEnvironment
    } | ConvertTo-Json -Depth 4 -Compress
    exit 0
}
if ($ConfigFile -ne (Join-Path $Root 'service.conf')) {
    throw '正式启动请使用 B 目录内的 service.conf；外部配置只允许检查。'
}
if ($runningApis.Count -gt 0) {
    throw 'B 的服务仍在运行。请从托盘退出后，再用这个入口启动，使性能配置生效。'
}
foreach ($entry in $engineEnvironment.GetEnumerator()) {
    [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
}
Start-Process -FilePath $launcherPath -WorkingDirectory $Root -WindowStyle Hidden
Write-Output '已通过现有启动器启动 B，性能配置将在引擎加载时生效。'
