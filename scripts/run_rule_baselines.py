"""规则基线（无 LLM、无未来函数）：同一 simworld、同一场景、同一执行/费用口径。

1) top7_daily: 每天按当时可见的最新 ret7d_closed 取前 7 名，等权、满仓（权重和<=1），次日收盘成交。
2) top7_exposure_matched: 选币仍是 top7 等权，但每天与 AI 决策保持完全同步的敞口节奏：
   - AI 当日 wait（无有效 publish）-> 基线同样 wait（维持现仓）；
   - AI 当日显式清仓 publish(target=[]) -> 基线同样 publish(target=[]) 清仓；
   - AI 当日 publish 总权重 W > 0 -> 基线按 top7 等权配至总权重 W。
"""
import argparse, asyncio, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from zhiheng.simworld import load_closes, build_world, run_world
from zhiheng.contracts import Decision, Target


def _resolve_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        return p
    rp = ROOT / p
    if rp.exists():
        return rp
    raise SystemExit(f'找不到文件: {raw}')


def top7(ctx):
    """按最新 available 的 ret7d_closed 选前 7 名，并列按代码字母序稳定排序。"""
    latest: dict[str, tuple[int, str, float]] = {}
    for e in ctx.get('evidence') or []:
        if e.get('metric') != 'ret7d_closed':
            continue
        try:
            v = float(e['value'])
        except Exception:
            continue
        s = e['subject']
        key = (int(e.get('available') or 0), str(e.get('id') or ''))
        if s not in latest or key > (latest[s][0], latest[s][1]):
            latest[s] = (key[0], key[1], v)
    return [s for s, _ in sorted(((s, rec[2]) for s, rec in latest.items()), key=lambda kv: (-kv[1], kv[0]))][:7]


def make_planner(exposure=None):
    async def planner(ctx):
        ranked = top7(ctx)
        if exposure is not None:
            day = (ctx.get('as_of') or 0) // 24 - 1
            if day not in exposure:
                # AI 当日未发布（wait），基线同步 wait 维持现仓，避免错当成 0.0 触发清仓
                return Decision('wait', '与 AI 同步观望：当日无有效发布，维持现仓')
            expo = max(0.0, min(1.0, float(exposure[day])))
            if expo <= 1e-9:
                # AI 当日显式清仓，基线必须同步发布空目标清仓，而不是 wait
                return Decision('publish', '与 AI 同步清仓：目标敞口为 0', target=[],
                                why_better='规则基线：与 AI 决策同步清仓转全现金')
        else:
            expo = 1.0
        if not ranked:
            return Decision('wait', '无候选：维持现仓')
        # 向下取整防 n=3/6/7 等除不尽时权重和超过 1.0 被引擎拒收
        w = math.floor(expo * 1_000_000 / len(ranked)) / 1_000_000
        tg = [Target(s, w) for s in ranked if w > 0]
        if not tg:
            return Decision('wait', '单标的权重过小：维持现仓')
        return Decision('publish', f'规则基线复核完成：top7(ret7d_closed) 等权，总权 {expo:.2f}',
                        target=tg, why_better=f'规则基线：7 日动量前 7 等权，总敞口 {expo:.2f}')
    return planner


def load_ai_exposure(path: Path) -> dict[int, float]:
    """读取 AI decisions.jsonl 的每日有效发布总敞口（跳过 rejected 决策）。"""
    expo: dict[int, float] = {}
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get('rejected'):
                continue
            if d.get('action') == 'publish' and isinstance(d.get('target'), list):
                # 兼容 strict_anon（day 为虚拟 0..N-1，真实 Unix 日记录在 sim_day）
                real_day = d.get('sim_day') if isinstance(d.get('sim_day'), int) else d['day']
                expo[int(real_day)] = sum(float(t['weight']) for t in d['target'])
    return expo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', default='scenarios/round2.json')
    ap.add_argument('--start', type=int, default=20376)
    ap.add_argument('--days', type=int, default=60)
    ap.add_argument('--ai-decisions', default=None, help='可选：AI 决策 decisions.jsonl，用于敞口匹配基线')
    a = ap.parse_args()

    uni = list(json.loads((ROOT / 'configs/binance-spot-7d.json').read_text(encoding='utf-8'))['universe'])
    closes = load_closes(uni)
    scen_p = _resolve_path(a.scenario)
    scen = json.loads(scen_p.read_text(encoding='utf-8')) if scen_p else {}
    world, meta, closes, uni = build_world(closes, uni, scen, seed=11)

    expo = {}
    if a.ai_decisions:
        ai_p = _resolve_path(a.ai_decisions)
        expo = load_ai_exposure(ai_p)
        if expo and not any(a.start <= k < a.start + a.days for k in expo):
            print(f'[run_rule_baselines] 警告: --ai-decisions 日期与模拟区间 [{a.start}, {a.start + a.days}) 零重叠，'
                  f'请检查 --start 与决策文件是否匹配', file=sys.stderr)
    else:
        print('skip top7_exposure_matched: 无 --ai-decisions', flush=True)

    results = {}
    arms = [('top7_daily', make_planner(None))]
    if expo: arms.append(('top7_exposure_matched', make_planner(expo)))
    for name, planner in arms:
        ld = ROOT / 'runs' / f'rule_{name}_{a.start}_{a.days}'
        out = asyncio.run(run_world(closes, a.start, a.days, scenario=scen, world=world,
                                    planner=planner, timeout=60, log_dir=ld, worker=None))
        results[name] = out['summary']
        print(name, json.dumps(out['summary'], ensure_ascii=False))
    (ROOT / 'runs' / 'rule_baselines.json').parent.mkdir(parents=True, exist_ok=True)
    (ROOT / 'runs' / 'rule_baselines.json').write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
