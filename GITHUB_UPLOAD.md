# GitHub Upload Guide

This folder is ready to be uploaded as a GitHub repository.

## Important

- Git is not currently available from the command line on this computer.
- Install Git for Windows first: https://git-scm.com/download/win
- During installation, choose the option that makes Git available from
  Command Prompt or PowerShell.

## Recommended Upload Method

Open PowerShell in this folder:

```powershell
cd C:\Users\admin\Documents\pce2tandem_app
```

Initialize the repository:

```powershell
git init
git add .
git commit -m "Initial release"
```

Create a new empty repository on GitHub, then connect it:

```powershell
git branch -M main
git remote add origin https://github.com/YOUR_ID/YOUR_REPOSITORY.git
git push -u origin main
```

Replace `YOUR_ID` and `YOUR_REPOSITORY` with your GitHub username and repository
name.

## Public vs Private

If the model files or `data/Database.xlsx` contain unpublished research data,
use a private repository.

## File Size Note

The largest model file is below GitHub's 100 MB single-file limit. If future
model files become larger than 100 MB, use Git LFS.
