"""仅供容器内执行。只接收经过挑选的验证数据，不挂载宿主目录。"""

import base64
import json
import subprocess
import sys
from pathlib import Path

# 1. 独立脚本进程的输出留在有容量限制的临时文件系统。
req = json.load(sys.stdin)
Path("data.json").write_text(json.dumps(req["data"]))
Path("task.py").write_text(
    'import json\ndata=json.load(open("data.json"))\n' + req["code"]
)
with open("log", "wb") as out:
    proc = subprocess.run(
        [sys.executable, "-IB", "task.py"],
        check=False,
        stdout=out,
        stderr=out,
        stdin=subprocess.DEVNULL,
    )
# 2. 仅回传固定名称的小型产物。
reply = {
    "exit": proc.returncode,
    "log": Path("log").read_bytes()[:4000].decode(errors="replace"),
}
for name in ("plot.png", "result.json"):
    p = Path(name)
    if p.is_file() and not p.is_symlink() and p.stat().st_size <= 512000:
        reply[name] = base64.b64encode(p.read_bytes()).decode()
print(json.dumps(reply))
