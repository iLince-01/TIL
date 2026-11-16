# -*- coding: utf-8 -*-
"""
幂等键与去重存储（运行时组件，属于产品代码，不是测试脚手架）
=============================================================
设计要点：
  1. 幂等键对模型透明 —— 模型不需要知道 request_id 的存在，
     由 (设备 + 动作 + 理由) 在时间窗内哈希自动生成。
     模型重试时会带着相同的参数再来，天然命中同一张号。
  2. 去重表落地为 JSONL，进程崩溃重启后仍然生效 —— 这是任务恢复的基础。
     内存表会在重启后失忆，等于没有幂等。
  3. 只在「指令已执行」后才写入去重表。执行前的失败（限频、离线）
     不写表，这样模型重试是真正的重试，而不是被误判成重放。
"""
import hashlib
import json
import os
import threading
import time
from datetime import datetime


def make_request_id(device_id: str, on: bool, reason: str, window: int = 60) -> str:
    """生成幂等键：同一(设备+动作+理由)在 window 秒内视为同一单。

    window 的取舍：太短则模型稍后重试会被当成新单；太长则用户
    真的想再做一次同样操作时会被误拦。60 秒对家庭场景是合理默认。
    """
    raw = f"{device_id}|{on}|{reason}"
    bucket = int(time.time()) // window
    return hashlib.sha1(f"{raw}|{bucket}".encode("utf-8")).hexdigest()[:16]


class IdemStore:
    """JSONL 落地的去重表。get/put 线程安全，重启后自动重放历史。"""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._map = {}          # req_id -> record
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        self._map[rec["req_id"]] = rec
                    except (json.JSONDecodeError, KeyError):
                        continue    # 容忍损坏行，不因一行坏数据拒绝启动
        except OSError as e:
            print(f"[warn] 幂等表读取失败: {e}")

    def get(self, req_id: str):
        with self._lock:
            rec = self._map.get(req_id)
            return dict(rec) if rec else None

    def put(self, req_id: str, state: str, result: dict) -> dict:
        """只应在指令产生真实副作用（或结果未知）之后调用。"""
        rec = {
            "req_id": req_id,
            "state": state,     # acked / acked_lost / unknown / reconciled
            "ts": datetime.now().isoformat(timespec="seconds"),
            "result": result,
        }
        with self._lock:
            self._map[req_id] = rec
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError as e:
                print(f"[warn] 幂等表写入失败: {e}")
        return rec
