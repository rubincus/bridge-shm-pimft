# Git upload checklist

From `C:\Investigacion\Puente\bridge-shm-pimft-git`:

```powershell
git init
git status
git add .
git commit -m "Initial bridge SHM PI-MF-T benchmark release"
```

Before pushing:

1. Check that no large files were added:

```powershell
git status --short
Get-ChildItem -Recurse -File | Sort-Object Length -Descending | Select-Object -First 20 FullName,Length
```

2. Confirm that ignored files are not needed:

```powershell
git status --ignored --short
```

3. Add a license before making the repository public.

4. If the repository is public, avoid committing raw Z24 arrays or any data
   whose redistribution rights are unclear.
