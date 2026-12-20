"""깃허브 릴리스로 업데이트 확인 / 설치.

- 최신 릴리스: https://api.github.com/repos/<REPO>/releases/latest (공개 저장소라 로그인 불필요)
- 릴리스에 zip 첨부 파일이 있으면 그걸, 없으면 깃허브가 만드는 소스 zip을 받는다
- 사용자 데이터는 지킨다: config.json, 학습된 숫자, 자동 등록 룬, 등록한 버프 아이콘, 로그, debug
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from urllib.parse import urlparse

from .config import BASE_DIR

REPO = "jhmo96/poe2-aura"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
ALLOWED_HOSTS = {"api.github.com", "github.com", "codeload.github.com", "objects.githubusercontent.com",
                 "release-assets.githubusercontent.com"}
VERSION_FILE = os.path.join(BASE_DIR, "VERSION")
MAX_ZIP = 80 * 1024 * 1024

# 업데이트해도 그대로 두는 것
KEEP_FILES = {"config.json", "buffaura.log", "VERSION"}
KEEP_DIRS = {"debug", ".git", "backup_prev", "__pycache__"}
# 새 버전에 있는 파일 중 '없는 것만' 추가하는 폴더 (사용자가 학습/등록한 내용 보존)
MERGE_DIRS = ("assets/digits", "assets/runes", "assets/templates")


def current_version() -> str:
    try:
        with open(VERSION_FILE, "r", encoding="utf-8") as f:
            return f.read().strip() or "0.0.0"
    except OSError:
        return "0.0.0"


def _vtuple(v: str) -> tuple:
    v = v.strip().lstrip("vV")
    out = []
    for part in v.replace("-", ".").split("."):
        out.append(int(part) if part.isdigit() else 0)
    return tuple(out + [0] * (4 - len(out)))


def is_newer(remote: str, local: str) -> bool:
    return _vtuple(remote) > _vtuple(local)


def _get(url: str, timeout: float = 10.0) -> bytes:
    if urlparse(url).scheme != "https" or urlparse(url).hostname not in ALLOWED_HOSTS:
        raise ValueError(f"허용되지 않은 주소: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "POE2-Buff-Aura-Updater",
                                               "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        final = r.geturl()
        if urlparse(final).hostname not in ALLOWED_HOSTS:
            raise ValueError(f"허용되지 않은 주소로 이동됨: {final}")
        data = r.read(MAX_ZIP + 1)
    if len(data) > MAX_ZIP:
        raise ValueError("파일이 너무 큽니다")
    return data


def check_latest() -> dict:
    """-> {"version", "tag", "notes", "zip_url", "newer", "current"}"""
    info = json.loads(_get(API_LATEST).decode("utf-8"))
    tag = info.get("tag_name", "")
    zip_url = ""
    for asset in info.get("assets", []):
        if asset.get("name", "").lower().endswith(".zip"):
            zip_url = asset.get("browser_download_url", "")
            break
    if not zip_url:
        zip_url = info.get("zipball_url", "")
    cur = current_version()
    return {"version": tag.lstrip("vV"), "tag": tag, "notes": (info.get("body") or "").strip(),
            "zip_url": zip_url, "current": cur, "newer": bool(tag) and is_newer(tag, cur)}


def _file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _find_root(folder: str) -> str:
    for dirpath, dirnames, filenames in os.walk(folder):
        if "main.py" in filenames and "buffaura" in dirnames:
            return dirpath
    raise FileNotFoundError("받은 파일에서 프로그램을 찾지 못했습니다 (main.py 없음)")


def apply_update(info: dict, log=print) -> bool:
    """받아서 설치. 반환: requirements.txt 가 바뀌어 패키지를 새로 설치했는지."""
    tmp = tempfile.mkdtemp(prefix="poe2aura_update_")
    try:
        log("새 버전 받는 중...")
        data = _get(info["zip_url"], timeout=60)
        zpath = os.path.join(tmp, "update.zip")
        with open(zpath, "wb") as f:
            f.write(data)
        ext = os.path.join(tmp, "x")
        with zipfile.ZipFile(zpath) as z:
            for zi in z.infolist():
                if not zi.flag_bits & 0x800:          # UTF-8 표시 없이 만든 압축: 한글 이름을 다시 읽음
                    try:
                        zi.filename = zi.filename.encode("cp437").decode("utf-8")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        pass
            for name in z.namelist():                 # 압축 안의 경로가 폴더 밖을 가리키지 않는지 확인
                target = os.path.realpath(os.path.join(ext, name))
                if not target.startswith(os.path.realpath(ext) + os.sep) and target != os.path.realpath(ext):
                    raise ValueError(f"잘못된 압축 경로: {name}")
            z.extractall(ext, members=z.infolist())
        src = _find_root(ext)

        # 이전 버전 백업 (코드 파일만, 직전 1개)
        backup = os.path.join(BASE_DIR, "backup_prev")
        shutil.rmtree(backup, ignore_errors=True)
        os.makedirs(backup, exist_ok=True)
        for name in os.listdir(BASE_DIR):
            if name in KEEP_DIRS or name in KEEP_FILES or name == "assets":
                continue
            p = os.path.join(BASE_DIR, name)
            if os.path.isdir(p):
                shutil.copytree(p, os.path.join(backup, name), ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy2(p, backup)

        old_req = os.path.join(BASE_DIR, "requirements.txt")
        old_req_hash = _file_hash(old_req) if os.path.exists(old_req) else ""

        try:
            log("파일 교체 중...")
            merge_roots = [os.path.normpath(m) for m in MERGE_DIRS]
            existing_hashes: dict[str, set] = {}
            for m in merge_roots:
                hs = set()
                for dp, _, fns in os.walk(os.path.join(BASE_DIR, m)):
                    for fn in fns:
                        hs.add(_file_hash(os.path.join(dp, fn)))
                existing_hashes[m] = hs
            for dp, dns, fns in os.walk(src):
                rel_dir = os.path.relpath(dp, src)
                parts = [] if rel_dir == "." else rel_dir.split(os.sep)
                if parts and (parts[0] in KEEP_DIRS or parts[0].startswith(".")):
                    dns[:] = []
                    continue
                dns[:] = [d for d in dns if d not in KEEP_DIRS and not d.startswith(".")]
                for fn in fns:
                    rel = os.path.normpath(os.path.join(rel_dir, fn))
                    if not parts and (fn in KEEP_FILES and os.path.exists(os.path.join(BASE_DIR, fn))):
                        continue                       # 사용자 설정 유지 (없을 때만 새로 놓음)
                    if not parts and fn.startswith("."):
                        continue
                    s_path, d_path = os.path.join(dp, fn), os.path.join(BASE_DIR, rel)
                    merge = next((m for m in merge_roots if rel.startswith(m + os.sep)), None)
                    if merge:
                        # 학습/등록 폴더: 없는 파일만 추가 (같은 내용이 이미 어딘가 있으면 건너뜀)
                        if os.path.exists(d_path) or _file_hash(s_path) in existing_hashes[merge]:
                            continue
                    os.makedirs(os.path.dirname(d_path), exist_ok=True)
                    shutil.copy2(s_path, d_path)
            with open(VERSION_FILE, "w", encoding="utf-8") as f:
                f.write(info["version"] + "\n")
        except Exception:
            # 교체 도중 실패 → 백업으로 되돌림
            log("업데이트 실패, 이전 버전으로 되돌리는 중...")
            for name in os.listdir(backup):
                sp, dp_ = os.path.join(backup, name), os.path.join(BASE_DIR, name)
                if os.path.isdir(sp):
                    shutil.rmtree(dp_, ignore_errors=True)
                    shutil.copytree(sp, dp_)
                else:
                    shutil.copy2(sp, dp_)
            raise

        new_req_hash = _file_hash(old_req) if os.path.exists(old_req) else ""
        if new_req_hash and new_req_hash != old_req_hash:
            log("필요한 패키지 설치 중...")
            py = sys.executable
            if py.lower().endswith("pythonw.exe"):
                cand = py[:-len("pythonw.exe")] + "python.exe"
                py = cand if os.path.exists(cand) else py
            flags = 0x08000000 if sys.platform == "win32" else 0   # CREATE_NO_WINDOW
            subprocess.run([py, "-m", "pip", "install", "-r", old_req], cwd=BASE_DIR,
                           creationflags=flags, check=False, timeout=600)
            return True
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def restart_app() -> None:
    """새 프로세스로 다시 실행 (현재 프로세스는 호출한 쪽에서 종료)."""
    flags = 0
    if sys.platform == "win32":
        flags = 0x00000008 | 0x00000200          # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([sys.executable, os.path.join(BASE_DIR, "main.py"), "--after-update"],
                     cwd=BASE_DIR, creationflags=flags, close_fds=True)
