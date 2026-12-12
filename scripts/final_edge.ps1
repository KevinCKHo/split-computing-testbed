<#
Final-report reruns, EDGE laptop (Intel CPU). Run in the repo folder with the venv active,
after the server is running (.\scripts\final_server.ps1 -Step serve) and pings OK.

  .\scripts\final_edge.ps1 -Step local      # A. full-local variance study (no server needed), ~15 min
  .\scripts\final_edge.ps1 -Step matrix     # B. baseline + 2x2 matrix, 3 repeats, shuffled, ~3 h (about 55 min per repeat)
  .\scripts\final_edge.ps1 -Step tail       # C. N = 1000 for the cells used in p99 claims, ~25 min
  .\scripts\final_edge.ps1 -Step analyze    # D. tables and figures into results\final\
  .\scripts\final_edge.ps1 -Step all        # A-D in order

Use the same cable / Wi-Fi network, AC power and power mode for every step, and write down
which link you used (the report asks for it).
#>
param([ValidateSet("local", "matrix", "tail", "analyze", "all")][string]$Step = "all",
      [int]$Repeats = 3, [int]$TailRequests = 1000, [double]$ServerMs = 0)
$ErrorActionPreference = "Stop"
$out = "results\final"
New-Item -ItemType Directory -Force $out | Out-Null
$steps = if ($Step -eq "all") { @("local", "matrix", "tail", "analyze") } else { @($Step) }

foreach ($s in $steps) {
    switch ($s) {
        "local" {
            python scripts\local_variance.py --threads 1 2 4 8 --blocks 3 --requests 300 --pause-s 20
        }
        "matrix" {
            python scripts\run_matrix.py --shaper app --repeats $Repeats --shuffle --baseline --settle-s 10 `
                --out "$out\raw.csv" --run-id "final_matrix"
        }
        "tail" {
            # the cells quoted for tail latency: full offload and split D at 100 Mbit/s, plus full local
            python scripts\run_matrix.py --shaper app --profiles bw100_d20 bw100_d100 `
                --only full_local full_offload split_D_layer4 --requests $TailRequests --settle-s 10 `
                --out "$out\raw_tail.csv" --run-id "final_tail"
        }
        "analyze" {
            $extra = if ($ServerMs -gt 0) { @("--server-ms", "$ServerMs") } else { @() }
            python analysis\analyze.py --raw "$out\raw.csv" --outdir "$out" --label "two-laptop testbed, Dec 11 rerun, 3 repeats" @extra
            python analysis\analyze.py --raw "$out\raw_tail.csv" --outdir "$out\tail" --label "tail cells, N = $TailRequests"
        }
    }
}
