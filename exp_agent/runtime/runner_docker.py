"""L2 诊断。Docker 不可用时拒绝执行，绝不在宿主解释器运行脚本。"""

import base64
import json
import subprocess
import threading
import uuid
from pathlib import Path


class DockerSandboxRunner:
    def __init__(self, artifacts: Path, timeout=15):
        self.artifacts = artifacts
        self.timeout = timeout

    def run(self, code, data):
        # 1. 标准输入传输白名单数据，完全禁用宿主文件挂载。
        name = "rea-" + uuid.uuid4().hex
        cmd = [
            "docker",
            "run",
            "-i",
            "--rm",
            "--pull=never",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--user",
            "65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=48",
            "--cpus=1",
            "--memory=384m",
            "--memory-swap=384m",
            "--log-driver=none",
            "--tmpfs",
            "/tmp:rw,nosuid,noexec,nodev,size=32m,mode=1777",
            "rea-analysis:1",
        ]
        buf = bytearray()
        with subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        ) as p:
            # 2. 限制输出，防止恶意脚本绕过容器入口的日志截断。
            def read():
                buf.extend(p.stdout.read(1500001))
                if len(buf) > 1500000 and p.poll() is None:
                    p.kill()

            def write():
                try:
                    with p.stdin:
                        p.stdin.write(json.dumps({"code": code, "data": data}).encode())
                except BrokenPipeError:
                    pass

            writer = threading.Thread(target=write)
            writer.start()
            reader = threading.Thread(target=read)
            reader.start()
            try:
                p.wait(timeout=self.timeout)
            finally:
                if p.poll() is None:
                    p.kill()
                writer.join(timeout=3)
                reader.join(timeout=3)
                if p.wait() != 0 or len(buf) > 1500000:
                    subprocess.run(
                        ["docker", "rm", "-f", name],
                        check=False,
                        capture_output=True,
                        timeout=10,
                    )
        if p.returncode or len(buf) > 1500000:
            raise RuntimeError(
                "容器启动失败或输出超限 " + buf[:300].decode(errors="replace")
            )
        reply = json.loads(buf)
        # 3. 所有返回内容均不可信，文件名只由宿主端决定。
        files = []
        for key in ("plot.png", "result.json"):
            if key in reply:
                raw = base64.b64decode(reply[key], validate=True)
                if len(raw) > 512000:
                    raise ValueError("产物过大")
                if key == "result.json":
                    json.loads(raw)
                elif not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("图像格式错误")
                path = self.artifacts / name / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                files.append(str(path))
        return {
            "exit": int(reply["exit"]),
            "log": str(reply["log"])[:4000],
            "files": files,
        }
