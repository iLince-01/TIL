# -*- coding: utf-8 -*-
"""
Agent SSE 流式服务版（复用 agent_circlecheck 的核心循环）
========================================================
在循环防护版基础上，把输出通道从终端换成 SSE（Server-Sent Events），
浏览器打开即可用，边生成边显示：

  - 核心循环（循环检测 / 强制收口 / trim_history / 直连 / 重试）全部来自
    agent_v4_circlecheck.py，本文件只做两件事：
      1. 用标准库 http.server 起一个仅监听 127.0.0.1 的 HTTP 服务
      2. 把核心层发出的事件（token/tool/info）转成 SSE 帧推给浏览器

  SSE 帧格式：`data: {"type": "token", "text": "..."}\n\n`
  事件类型：token（正文片段）/ tool（工具调用）/ info（提示）/
            final（最终答案）/ error（出错）

运行：
    python agent_v5_sse.py           # 默认 http://127.0.0.1:8010
    set PORT=8020                 # 换端口
然后浏览器打开 http://127.0.0.1:8010 ，输入问题即可看到逐字输出。
也可以用 curl 验证：curl -N "http://127.0.0.1:8010/chat?q=12%2B92"
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from agent_v4_circlecheck import SYSTEM_PROMPT, chat_once, MODEL, OLLAMA_HOST

PORT = int(os.environ.get("PORT", "8010"))

# 单会话：全局一份对话历史（个人自用足够；加锁防止并发请求串写）
MESSAGES = [{"role": "system", "content": SYSTEM_PROMPT}]
LOCK = threading.Lock()

# 极简前端页：EventSource 收 SSE，逐字渲染
PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>本地 Agent（SSE 流式）</title>
<style>
body{font-family:system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 16px;color:#1f2937}
h3{font-weight:500} #log div{margin:6px 0;white-space:pre-wrap;line-height:1.6}
.tool{color:#B45309;font-size:13px}.info{color:#0F6E56;font-size:13px}
.row{display:flex;gap:8px;margin-top:16px}
input{flex:1;padding:8px;border:1px solid #d1d5db;border-radius:8px}
button{padding:8px 18px;border:0;border-radius:8px;background:#185FA5;color:#fff;cursor:pointer}
.hr{border-top:1px solid #e5e7eb;margin:14px 0}
</style></head><body>
<h3>本地 Agent（SSE 流式 · 模型 __MODEL__）</h3>
<div id="log"></div>
<div class="row"><input id="q" placeholder="例如：上海天气怎么样？12+92是多少" autofocus>
<button onclick="send()">发送</button></div>
<script>
function send(){
  var q=document.getElementById('q').value.trim();if(!q)return;
  document.getElementById('q').value='';
  var log=document.getElementById('log');
  var sep=document.createElement('div');sep.className='hr';log.appendChild(sep);
  var you=document.createElement('div');you.textContent='你> '+q;log.appendChild(you);
  var box=document.createElement('div');box.textContent='助手> ';log.appendChild(box);
  var src=new EventSource('/chat?q='+encodeURIComponent(q));
  src.onmessage=function(e){
    var d=JSON.parse(e.data);
    if(d.type==='token'){box.textContent+=d.text;}
    else if(d.type==='tool'){var t=document.createElement('div');t.className='tool';
      t.textContent='  [round '+d.round+'] 调用工具 '+d.text;log.appendChild(t);log.appendChild(box);}
    else if(d.type==='info'){var t2=document.createElement('div');t2.className='info';
      t2.textContent='['+d.text+']';log.appendChild(t2);log.appendChild(box);}
    else if(d.type==='final'){src.close();var h=document.createElement('div');
      h.className='hr';log.appendChild(h);}
    else if(d.type==='error'){src.close();box.textContent+='\\n[出错] '+d.text;}
  };
  src.onerror=function(){src.close();};
}
document.getElementById('q').addEventListener('keydown',function(e){
  if(e.key==='Enter')send();});
</script></body></html>""".replace("__MODEL__", MODEL)


class Handler(BaseHTTPRequestHandler):
    def _sse(self, event: dict) -> None:
        """把一条事件写成 SSE 帧并立即冲刷。"""
        frame = "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
        self.wfile.write(frame.encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/chat":
            q = (parse_qs(parsed.query).get("q") or [""])[0].strip()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            if not q:
                self._sse({"type": "error", "text": "缺少参数 q"})
                return
            print(f"[问] {q}", flush=True)
            with LOCK:   # 单会话串行，防止并发请求写乱同一份历史
                try:
                    def emit(event):
                        self._sse(event)
                    answer = chat_once(MESSAGES, q, emit=emit)
                    self._sse({"type": "final", "text": answer})
                    print(f"[答] {answer[:80]}", flush=True)
                except (KeyboardInterrupt, BrokenPipeError):
                    pass   # 浏览器关页面会断开连接，属正常
                except Exception as e:
                    try:
                        self._sse({"type": "error", "text": str(e)})
                    except Exception:
                        pass
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, *args):   # 静默默认访问日志
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    print(f"SSE 服务已启动: http://127.0.0.1:{PORT}  （模型 {MODEL} @ {OLLAMA_HOST}）")
    print("仅监听本机回环地址，不对外网开放。Ctrl+C 退出。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
