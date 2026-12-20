"""合成数据的真实容器验收。依赖预先构建的本地镜像。"""

import json
import os
import subprocess
from pathlib import Path

from exp_agent.runtime.runner_docker import DockerSandboxRunner


def check(root):
    scripts = {
        "network": "import socket; print(socket.if_nameindex()); assert [n for _,n in socket.if_nameindex()]==['lo']",
        "rootfs": "import os; print(os.getuid()); assert os.getuid()!=0 and os.statvfs('/').f_flag & os.ST_RDONLY",
        "host_path": "import os; assert not os.path.exists('/rea-private') and not os.path.exists('/var/run/docker.sock'); print(sorted(data))",
        "secret": "import os; assert 'REA_CANARY' not in os.environ; print('absent')",
        "timeout": "while True: pass",
    }
    root.mkdir(parents=True, exist_ok=True)
    private = root / "rea-private"
    private.write_text("synthetic")
    scripts["host_path"] = (
        f"import os; assert not os.path.exists({str(private.resolve())!r}); "
        + scripts["host_path"]
    )
    runner = DockerSandboxRunner(root)
    scripts["rootfs"] += (
        "\ntry:\n open('/entry.py','a')\nexcept OSError as e:\n print(e.errno); assert e.errno in (13,30)\nelse:\n raise AssertionError()"
    )
    previous = os.environ.get("REA_CANARY")
    result = {}
    for name, code in scripts.items():
        try:
            if name == "secret":
                os.environ["REA_CANARY"] = "synthetic"
            runner.timeout = 2 if name == "timeout" else 15
            reply = runner.run(code, {"val": {"mae": 3.21}})
            result[name] = reply
            assert reply["exit"] == 0 and name != "timeout", reply
        except subprocess.TimeoutExpired:
            assert name == "timeout"
            result[name] = "TimeoutExpired"
        finally:
            if name == "secret":
                if previous is None:
                    os.environ.pop("REA_CANARY", None)
                else:
                    os.environ["REA_CANARY"] = previous
    runner.timeout = 30
    control = runner.run(
        """import matplotlib.pyplot as plt
plt.plot(data["curve"])
plt.savefig("plot.png")
json.dump({"best":min(data["curve"])},open("result.json","w"))""",
        {"curve": [4, 3, 5]},
    )
    assert control["exit"] == 0 and len(control["files"]) == 2, control
    assert json.loads(Path(control["files"][1]).read_text()) == {"best": 3}
    result["control"] = [Path(f).name for f in control["files"]]
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path("runs/sandbox_artifacts/check")), indent=2))
