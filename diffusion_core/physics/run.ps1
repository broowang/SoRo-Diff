param([int]$first=1, [int]$last=5)
python -m diffusion_core.physics.launch train --first $first --last $last
if ($LASTEXITCODE) { throw "Training failed ($LASTEXITCODE)" }
