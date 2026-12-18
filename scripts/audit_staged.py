"""Review staged Git objects before storing or sharing the project source."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_SUFFIXES = {".py", ".md", ".toml", ".txt", ".yml", ".yaml", ".sh"}
BLOCKED_DIRS = {"data", "models", "results", "outputs", "work", "experiments", "Project_Management"}
SECRET = re.compile(rb"gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{25,}|"
                    rb"AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
LOCAL = re.compile(rb"(?:/Users/|/private/tmp/)[A-Za-z0-9_.-]")
SPECIAL = {".gitignore", "docs/verified-floor-mae.svg", "website/index.html", "website/app.js", "website/style.css", "website/estimates.js", "docs/comparison.svg"}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def main():
    names = [x.decode() for x in git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split(b"\0") if x]
    if not names:
        print("No new or modified staged files.")
    failures = []
    for name in names:
        path = Path(name)
        if (set(path.parts) & BLOCKED_DIRS or
                (name not in SPECIAL and path.suffix.lower() not in ALLOWED_SUFFIXES)):
            failures.append(f"Unexpected artifact on the release allowlist: {name}")
            continue
        stat = git("ls-files", "--stage", "--", name).decode()
        code = git("show", ":" + name)
        if not stat.startswith(("100644 ", "100755 ")):
            failures.append(f"Staged entry must be a regular file: {name}")
        if len(code) > 300_000 or b"\0" in code:
            failures.append(f"Unexpected binary/large content: {name}")
        if SECRET.search(code) or LOCAL.search(code):
            failures.append(f"Credential-like or machine-specific text: {name}")
        if path.suffix == ".svg" and (b"<image" in code or b"href=\"http" in code):
            failures.append(f"Figure contains an embedded or linked image: {name}")
        print(f"{len(code):>7}  {name}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Checked {len(names)} staged files. Review the staged diff before committing.")


if __name__ == "__main__":
    main()
