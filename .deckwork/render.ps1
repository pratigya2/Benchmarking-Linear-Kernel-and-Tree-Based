param([string]$pptx, [string]$outdir)
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open($pptx, $true, $false, $false)
New-Item -ItemType Directory -Force -Path $outdir | Out-Null
$i = 1
foreach ($s in $pres.Slides) { $s.Export((Join-Path $outdir ("slide{0:D2}.png" -f $i)), "PNG", 1600, 900); $i++ }
$pres.Close()
$app.Quit()
