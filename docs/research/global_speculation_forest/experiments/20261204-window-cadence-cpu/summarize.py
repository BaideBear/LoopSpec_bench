"""Synthetic causal work counts only: no GPU timing or model accuracy claim."""
import csv
import json
from pathlib import Path

from bench.recurrent.packloop import PackLoopFixed
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor

HERE = Path(__file__).resolve().parent


def main():
    rows = []
    for period in (0, 3, 2):
        def predict(prefix, role):
            token = (prefix[-1]+1) % 67
            wrong = role != 'target' and period and sum(prefix) % period == 0
            return Readout((token+bool(wrong)) % 67)
        requests = [Request(str(i), (i+3, 5+i), 64) for i in range(4)]
        expected = Runtime(OracleExecutor(predict), 4, 4).run(
            requests, lambda r: GreedyPipeline(r, 4))
        for cadence in (1, 2, 4, 8):
            e = OracleExecutor(predict)
            result = Runtime(e, 4, 128).run(requests, lambda r: PackLoopFixed(
                r, 4, 1, width=8, block=8, cadence=cadence, copy_proposals=False, screen_all=False))
            assert {k: r.tokens for k, r in result.requests.items()} == {
                k: r.tokens for k, r in expected.requests.items()}
            rows.append(dict(synthetic_wrong_prefix_period=period, cadence=cadence,
                core_forwards=result.forwards, actual_rows=sum(r.loop_rows for r in result.requests.values()),
                readout_passes=sum(any(l.readout is not None for l in b) for b in e.batches),
                target_readout_passes=sum(any(l.readout == 'target' for l in b) for b in e.batches),
                readout_rows=sum(l.readout is not None for b in e.batches for l in b), exact=True))
    result = dict(role='synthetic_cpu_mechanism_only', formal_groups=0, gpu_measurements=0,
        target_depth=4, draft_depth=1, batch=4, output_tokens_per_request=64,
        copy_proposals=False, intermediate_feedback=False, rows=rows,
        conclusion='Holding the first deep gate did not reduce serial core count here; GPU attention batching may still differ and is unmeasured')
    (HERE/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    with (HERE/'metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    table = ''.join('<tr>'+''.join(f'<td>{r[k]}</td>' for k in rows[0])+'</tr>' for r in rows)
    (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>验证等待窗口：CPU机制反证</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:20px;line-height:1.6}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style>
<h1>只延后深层准入，没有减少本控制的串行轮数</h1>
<p>合成CPU因果执行计数；不是A800模型测速、接受率估计或正式64次结果。四请求、每请求64输出，T4/R1、无copy、无额外深层反馈，固定同一目标函数。period是依赖前缀的错误生成规则，不是实测拒绝率。</p>
<p>草稿完全正确时，cadence1/2/4/8的core为66/68/66/66；两种拒绝规则下等待均增加core。此控制不支持“攒更长验证窗口就减少串行forward”的推断。目标读出调用数和行打包仍可能影响GPU时间，本实验没有测量，不能扩大为所有窗口策略无效。</p>
<table><tr>'''+''.join(f'<th>{k}</th>' for k in rows[0])+'''</tr>'''+table+'''</table>
<p><a href="metrics.csv">CSV</a> · <a href="audit.json">设置与计数</a> · <a href="README.md">边界</a> · <a href="../index.html">实验索引</a></p></html>''')
    print(json.dumps(dict(status='exact_synthetic_causal_counts', controls=len(rows), gpu_measurements=0)))


if __name__ == '__main__': main()
