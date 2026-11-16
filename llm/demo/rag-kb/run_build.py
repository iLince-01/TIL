"""一键跑完建库三步：解析 → 切分 → 索引。

用法：
    python run_build.py            # 增量建库
    python run_build.py --rebuild  # 清空重建（换 embedding 模型后必须）
"""
import subprocess
import sys

steps = [
    ["step1_parse.py"],
    ["step2_chunk.py"],
    ["step3_index.py"] + (["--rebuild"] if "--rebuild" in sys.argv else []),
]

for cmd in steps:
    print(f"\n=== {' '.join(cmd)} ===")
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        sys.exit(r.returncode)

print("\n建库完成，可以开始问答：python step5_chat.py")
