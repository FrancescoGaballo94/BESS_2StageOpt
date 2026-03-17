# setup_project.ps1
$folders = @(
    "src\bess_opt",
    "notebooks", "tests", "models", 
    "data\raw", "data\processed",
    "api", "dashboard", "configs", "scripts"
)

$files = @(
    "README.md", "pyproject.toml", ".gitignore",
    "src\bess_opt\__init__.py", "src\bess_opt\config.py", "src\bess_opt\optimizer.py",
    "notebooks\01_data_exploration.ipynb", "notebooks\02_optimizer_demo.ipynb",
    "tests\test_optimizer.py", "api\main.py", "dashboard\app.py"
)

# Create folders
foreach ($folder in $folders) { New-Item -ItemType Directory -Force -Path $folder | Out-Null }
Write-Host "✅ Folders created"

# Create empty files  
foreach ($file in $files) { New-Item -ItemType File -Force -Path $file | Out-Null }
Write-Host "✅ Files created"

Write-Host "🎉 MLOps structure ready! Open in VS Code."