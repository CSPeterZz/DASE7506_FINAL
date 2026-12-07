import csv
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import experiment_v3 as e


def fake_call(text, tokens=30):
    return {"content":text, "usage":{"prompt_tokens":20,"completion_tokens":tokens-20,"total_tokens":tokens},
            "latency_sec":0.01,"finish_reason":"stop"}

class SequenceClient:
    def __init__(self, responses):
        self.responses=iter(responses)
        self.messages=[]
    def __call__(self,messages):
        self.messages.append(messages)
        return fake_call(next(self.responses))


class CoreTests(unittest.TestCase):
    def test_answer_format(self):
        self.assertEqual(e.parse_action("7*12=84.\n**Final:** 75"),("final","75"))
        self.assertEqual(e.parse_action("FINAL: $1,200.25"),("final","1200.25"))
        self.assertEqual(e.parse_action("FINAL: -3.5"),("final","-3.5"))
        self.assertEqual(e.parse_action("MULTIPLY 5*7=35"),("invalid",None))
        self.assertEqual(e.parse_action("CALC: 4*2\nFINAL: 8"),("invalid",None))
        self.assertEqual(e.parse_action("FINAL: 75\nMore text"),("invalid",None))
        self.assertEqual(e.parse_action("<think>FINAL: 34</think>\nFINAL: 75"),("final","75"))
        self.assertEqual(e.score("0.3","0.30000000000000004"),1)
        self.assertEqual(e.score("6000000","6000001"),0)
    def test_safe_calculator(self):
        for expr, result in [("7*12-9","75"),("(49-1)/2","24"),("0.1+0.2","0.3"),("-100+2*7","-86")]:
            self.assertEqual(e.calculator(expr),result)
        for expr in ["__import__('os')","3**20","3//2","1/0","x+2","1,000*2","[1]","1e99"]:
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    e.calculator(expr)
    def test_routing(self):
        self.assertFalse(e.route("no_tool","2000 apples",Decimal(1000)))
        self.assertTrue(e.route("always_tool","2 apples",Decimal(1000)))
        self.assertFalse(e.route("adaptive_tool","999 apples",Decimal(1000)))
        self.assertTrue(e.route("adaptive_tool","-1,000 apples",Decimal(1000)))
    def test_tool_loop(self):
        client=SequenceClient(["Need calculate.\nCALC: 7*12","CALC: 84-9","FINAL: 75"])
        r=e.solve(client,"Problem",True)
        self.assertEqual(r["prediction"],"75")
        self.assertEqual(r["tool_calls"],2)
        self.assertEqual(r["total_tokens"],90)
        self.assertEqual(r["llm_calls"],3)
        self.assertIn("Observation: 84",client.messages[1][-1]["content"])
        self.assertIn("Observation: 75",client.messages[2][-1]["content"])
        self.assertIn("Return FINAL",client.messages[2][-1]["content"])
    def test_mixed_action_is_executed_and_suffix_is_discarded(self):
        client=SequenceClient(["Reasoning\nCALC: 7*12-9\nOBSERVATION: 100\nFINAL: 100", "FINAL: 75"])
        r=e.solve(client,"Problem",True)
        self.assertEqual(r["prediction"],"75")
        self.assertEqual(r["tool_calls"],1)
        self.assertEqual(r["protocol_recoveries"],1)
        self.assertEqual(r["format_repairs"],0)
        self.assertEqual(client.messages[1][-2]["content"],"Reasoning\nCALC: 7*12-9")
        self.assertIn("Observation: 75",client.messages[1][-1]["content"])
        self.assertNotIn("FINAL: 100",str(client.messages[1]))
        self.assertIn("FINAL: 100",r["calls"][0]["content"])
        self.assertEqual(e.parse_turn("OBSERVATION: 5\nCALC: 2+2",True)[0],"invalid")
        self.assertEqual(e.parse_turn("CALC: 2+2\nFINAL: 4",False)[0],"invalid")

    def test_observed_action_aliases_and_inline_forms(self):
        for text in ["CAL: 4*7", "CAL 4*7", "Compute the total. CALC: 4*7",
                     "CALC: 4*7 FINAL: 999", "Numbers. CAL: 4*7", "CAL: 4*7 = 999"]:
            with self.subTest(text=text):
                r=e.solve(SequenceClient([text,"FINAL: 28"]),"Problem",True)
                self.assertEqual(r["prediction"],"28")
                self.assertEqual(r["tool_calls"],1)
                self.assertEqual(r["format_repairs"],0)
        self.assertEqual(e.parse_action("The result is 28. FINAL: 28"),("final","28"))
        self.assertEqual(e.parse_action("Cal has 12 marbles."),("invalid",None))
        self.assertEqual(e.parse_action("CAL 12 marbles"),("invalid",None))
        self.assertEqual(e.parse_action("CAL: 4*7 FINAL: 28"),("invalid",None))
        r=e.solve(SequenceClient(["CAL: 4*7","FINAL: 28"]),"Problem",False)
        self.assertEqual(r["tool_calls"],0)
        self.assertEqual(r["prediction"],"28")
        client=SequenceClient(["CALC: 4*7 FINAL: 999","FINAL: 28"])
        r=e.solve(client,"Problem",True)
        self.assertEqual(r["protocol_recoveries"],1)
        self.assertNotIn("FINAL: 999",str(client.messages[1]))

    def test_error_recovery(self):
        client=SequenceClient(["CALC: 1/0","CALC: 75*1","FINAL: 75"])
        r=e.solve(client,"Problem",True)
        self.assertEqual(r["calculator_errors"],1)
        self.assertEqual(r["prediction"],"75")
        client=SequenceClient(["Wrong format","FINAL: 75"])
        r=e.solve(client,"Problem",False)
        self.assertEqual(r["prediction"],"75")
        self.assertEqual(r["format_repairs"],1)
        self.assertEqual(r["tool_calls"],0)
    def test_budget_and_no_tool(self):
        r=e.solve(SequenceClient(["CALC: 3*2","CALC: 4*2","CALC: 5*2","CALC: 6*2"]),"Problem",True)
        self.assertEqual(r["tool_calls"],2)
        self.assertEqual(r["llm_calls"],4)
        self.assertIsNone(r["prediction"])
        r=e.solve(SequenceClient(["CALC: 2*2","FINAL: 4"]),"Problem",False)
        self.assertEqual(r["tool_calls"],0)
        self.assertEqual(r["prediction"],"4")


class IntegrationTests(unittest.TestCase):
    def test_full_run_resume_and_rebuild(self):
        counters={"posts":0}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def send_json(self,obj):
                raw=json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(raw)))
                self.end_headers();self.wfile.write(raw)
            def do_GET(self):
                self.send_json({"data":[{"id":"fake-qwen"}]})
            def do_POST(self):
                counters["posts"]+=1
                payload=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                msgs=payload["messages"]
                if "You may use an external calculator" in msgs[0]["content"] and len(msgs)==2:
                    content="CALC: 7*12-9"
                else:
                    content="**FINAL:** 75"
                self.send_json({"choices":[{"message":{"content":content},"finish_reason":"stop"}],
                                "usage":{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}})
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                data=root/"data";data.mkdir()
                sample=data/"pilot_pairs.jsonl"
                pair={"pair_id":"gsm8k_0001_hard_0002","gsm8k_id":1,"hard_id":2,"split":"pilot",
                      "gsm8k_question":"7*12-9?","hard_question":"Include 1000. What is 7*12-9?",
                      "gsm8k_gold":"75","hard_gold":"75"}
                sample.write_text(json.dumps(pair)+"\n",encoding="utf-8")
                (data/"manifest.json").write_text(json.dumps({"sha256":{sample.name:e.sha(sample)}}),encoding="utf-8")
                run=[sys.executable,str(Path(e.__file__).resolve()),"run","--data",str(data),"--output",str(root/"run"),
                     "--base-url",f"http://127.0.0.1:{server.server_port}/v1"]
                p=subprocess.run(run,cwd=root,capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                out=root/"run"
                with (out/"summary.csv").open(encoding="utf-8-sig") as f:
                    summary=list(csv.DictReader(f))
                self.assertEqual(len(summary),6)
                self.assertTrue(all(float(r["accuracy_pct"])==100 for r in summary))
                self.assertEqual(len(e.jsonl_read(out/"results.jsonl")),6)
                # 6 solutions + 3 tool calls (two always-tool, one adaptive-hard)
                self.assertEqual(counters["posts"],9)
                summary_bytes=(out/"summary.csv").read_bytes()
                compare_bytes=(out/"comparisons.csv").read_bytes()
                p=subprocess.run(run,cwd=root,capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                self.assertEqual(counters["posts"],9)
                # Ensure reconstruction works from only config + exported JSONL.
                import shutil
                shutil.rmtree(out/"records")
                p=subprocess.run([sys.executable,str(Path(e.__file__).resolve()),"rebuild","--run-dir",str(out)],capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                self.assertEqual((out/"summary.csv").read_bytes(),summary_bytes)
                self.assertEqual((out/"comparisons.csv").read_bytes(),compare_bytes)
                self.assertEqual(counters["posts"],9)
        finally:
            server.shutdown();server.server_close();thread.join()


if __name__=="__main__":
    unittest.main()
