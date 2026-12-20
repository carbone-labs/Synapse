"""Eğitimleri izleme menüsü (masaüstündeki "VEX Egitimleri" kısayolu bunu açar)."""
import glob
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_FILE = os.path.join(HERE, "server.json")     # isteğe bağlı: {"host": "kullanici@sunucu", "path": "/.../pkg", "key": "~/.ssh/anahtar"}


def sync():
    """Sunucudaki yeni aşama kayıtlarını indir; bağlantı yoksa yereldekilerle devam et."""
    if not os.path.exists(SERVER_FILE):
        return
    with open(SERVER_FILE) as f:
        srv = json.load(f)
    print("Sunucudaki yeni aşamalar indiriliyor...", flush=True)
    try:
        p = subprocess.run(["ssh", "-i", os.path.expanduser(srv["key"]), "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", srv["host"],
                            f"cd {shlex.quote(srv['path'])} && tar c runs"], capture_output=True, stdin=subprocess.DEVNULL, timeout=120)
        with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
            t.extractall(HERE, filter="data")
        print("Güncel.")
    except (OSError, subprocess.SubprocessError, tarfile.TarError):
        print("Sunucuya ulaşılamadı; bilgisayardaki kayıtlar gösteriliyor.")


def runs():
    out = []
    for d in sorted(glob.glob(os.path.join(HERE, "runs", "*"))):
        st = sorted(int(f[-7:-4]) for f in glob.glob(os.path.join(d, "stages", "stage_*.zip")))
        if not st:
            continue
        try:
            with open(os.path.join(d, "run.json")) as f:
                info = json.load(f)
        except (OSError, ValueError):
            info = {}
        out.append((os.path.basename(d), info.get("env") == "3d", info.get("timesteps", 0), st))
    return out


def main():
    os.chdir(HERE)
    sync()
    while True:
        rs = runs()
        print("\n=== VEX EĞİTİMLERİ ===")
        for i, (name, is3d, steps, st) in enumerate(rs, 1):
            print(f" {i:2}) {'3D' if is3d else '2D'}  {name:<14} {steps:>10,} adım   aşamalar: %{st[0]} - %{st[-1]}")
        print("  r) 3D referans otonom   w) WASD ile sür (2D)   y) sunucudan yenile   q) çıkış")
        c = input("Seçimin: ").strip().lower()
        if c == "q":
            return
        if c == "y":
            sync()
        elif c == "r":
            subprocess.run([sys.executable, "watch3d.py", "--scripted"])
        elif c == "w":
            subprocess.run([sys.executable, "drive.py"])
        elif c.isdigit() and 1 <= int(c) <= len(rs):
            name, is3d, _, st = rs[int(c) - 1]
            s = input("Hangi aşama? (ör. 50; hepsi için Enter): ").strip().lstrip("%")
            cmd = [sys.executable, "watch3d.py" if is3d else "watch.py", "--run", f"runs/{name}", "--no-test"]
            if s:
                if not s.isdigit() or int(s) not in st:
                    print("Bu aşama yok. Olanlar:", ", ".join(f"%{x}" for x in st))
                    continue
                cmd += ["--only", s]
            print("Pencere açılıyor; kapatınca menüye dönersin."
                  + (" (SAĞ OK: sonraki aşama, AŞAĞI OK: baştan, BOŞLUK: duraklat)" if is3d else ""))
            subprocess.run(cmd)
        else:
            print("Anlaşılmadı.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        pass
