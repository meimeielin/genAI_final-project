"""測試用的假 OpenAI 相容伺服器：回傳固定格式的內容，用來驗證程式流程（不代表模型品質）。"""
import hashlib, json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

def vec(text):
    h = hashlib.sha256(text.encode()).digest()
    # 讓相同關鍵字的文字有相近向量：用字元 bigram 雜湊到 64 維
    v = [0.0] * 64
    t = "".join(ch for ch in text if '\u4e00' <= ch <= '\u9fff')
    for i in range(len(t) - 1):
        v[int(hashlib.md5(t[i:i+2].encode()).hexdigest(), 16) % 64] += 1
    return v

class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path.endswith('/embeddings'):
            out = {"data": [{"index": i, "embedding": vec(t)} for i, t in enumerate(body["input"])]}
        else:
            sys_p = body['messages'][0]['content']; user = body['messages'][1]['content']
            if '安全審查員' in sys_p: c = '{"level":"self","reason":"表達撐不下去"}'
            elif '分派員' in sys_p:
                intent = "perspective" if "聽起來" in user else "knowledge"
                c = json.dumps({"intent": intent, "disorder": "depression" if "憂鬱" in user else None, "sentence": "加油"})
            elif '溝通的教練' in sys_p and '整段演練' in sys_p: c = '{"summary":"整體有承認感受。","strengths":["不批判","表達陪伴"],"improve":["多問需要","少給建議"]}'
            elif '溝通的教練' in sys_p:
                score = 5 if ("我在" in user or "不用急" in user) else (1 if "想開" in user else 3)
                c = '```json\n' + json.dumps({"score": score, "good": "有回應", "tip": "先承認感受", "example": "聽起來你很累，我在"}) + '\n```'
            elif '扮演' in sys_p: c = "……嗯，沒事啦，不想麻煩你。"
            elif '視角轉換' in sys_p: c = '{"heard":"「你一定覺得我做不到」","mechanism":"讀心術","why":"憂鬱時容易負向解讀 [1]","better":"需要的話我都在","tip":"先問需要"}'
            elif '反向翻譯' in sys_p: c = '{"feeling":"疲憊","need":"陪伴","avoid":"「你想太多」會否定感受","reply":"我在，不用急","why":"[1]"}'
            elif '知識助教' in sys_p: c = '妄想是想法層面 [1]，幻覺是感官層面 [1]。'
            else: c = '「他們一定在笑我，我是個神經病」'
            out = {"choices": [{"message": {"content": c}}]}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(data)
    def log_message(self, *a): pass

HTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8765), H).serve_forever()
