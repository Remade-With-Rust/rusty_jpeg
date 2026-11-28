# NOTE: PowerShell variables are case-insensitive; keep arm results ($ra/$rb) distinct from exe paths ($ExeA/$ExeB).
# ABBA decode-speed gate: rusty_jpeg 0.5.0 (A) vs this branch (B), decode_bench example
# (rusty_alloc global allocator in both), single-threaded RGB decode, process pinned to
# one core at High priority. Wall from Stopwatch (QPC); CPU/wall printed per sample as
# the validity check (descheduled or multi-core samples void the pair).
param(
  [string]$File,
  [int]$Reps = 20,
  [int]$Rounds = 12,
  [switch]$NullArm
)
$dir = "F:\cargo-targets\rj-recover-corpus\bench"
$ExeA = Join-Path $dir "A_base.exe"
$ExeB = if ($NullArm) { $ExeA } else { Join-Path $dir "B_new.exe" }
function Run-Arm([string]$exe) {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $p = Start-Process -FilePath $exe -ArgumentList @("`"$File`"", $Reps, "rgb", "st") -PassThru -WindowStyle Hidden
  $null = $p.Handle
  $p.ProcessorAffinity = [IntPtr]8
  $p.PriorityClass = 'High'
  $p.WaitForExit()
  $sw.Stop()
  [pscustomobject]@{ wall = $sw.Elapsed.TotalMilliseconds; cpu = $p.TotalProcessorTime.TotalMilliseconds }
}
$ratios = @(); $wins = 0; $n = 0; $minA = 1e18; $minB = 1e18
for ($r = 0; $r -lt $Rounds; $r++) {
  if ($r % 2 -eq 0) { $ra = Run-Arm $ExeA; $rb = Run-Arm $ExeB } else { $rb = Run-Arm $ExeB; $ra = Run-Arm $ExeA }
  $ratios += $rb.wall / $ra.wall; $n++
  if ($rb.wall -lt $ra.wall) { $wins++ }
  $minA = [Math]::Min($minA, $ra.wall); $minB = [Math]::Min($minB, $rb.wall)
  "{0,2} A {1,8:N1} ms (cpu/wall {2:N2})  B {3,8:N1} ms (cpu/wall {4:N2})  B/A {5:N4}" -f $r, $ra.wall, ($ra.cpu / $ra.wall), $rb.wall, ($rb.cpu / $rb.wall), ($rb.wall / $ra.wall)
}
$sorted = $ratios | Sort-Object
$med = $sorted[[int][Math]::Floor($n / 2)]
$z = ($wins - $n / 2) / (0.5 * [Math]::Sqrt($n))
"method: pinned core 3, High, wall=Stopwatch(QPC), ABBA rounds=$Rounds reps/run=$Reps, null=$NullArm"
"file: $File"
"median B/A {0:N4}  min-of-N B/A {1:N4}  B faster {2}/{3}  z={4:N2}" -f $med, ($minB / $minA), $wins, $n, $z
