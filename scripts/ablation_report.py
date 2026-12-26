"""Two controlled ablations on a finished truman run (no model calls, ledger-only).

W-test (固定持仓 → 权重能力): same coins as the AI picked, same total exposure W,
    only weights change: AI weights vs equal weights.
S-test (固定七日 → 选股能力): equal weights + same total exposure W both sides;
    AI's coin list vs the 7-day-closed-return top-n list from the same universe.

Usage: python scripts/ablation_report.py runs/truman_<tag>_<ts> [--write]
Writes <run_dir>/ablation.json with --write.
"""
from __future__ import annotations
import argparse, gzip, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from zhiheng.broker import compute_orders

FEE = 0.001


def _open_jsonl(base_path: Path):
    """兼容读取普通 .jsonl 与压缩 .jsonl.gz，并自动跳过空行。"""
    if base_path.exists():
        return open(base_path, encoding='utf-8')
    gz = base_path.with_name(base_path.name + '.gz')
    if gz.exists():
        return gzip.open(gz, 'rt', encoding='utf-8')
    raise FileNotFoundError(f'missing {base_path} (and {gz})')


def load_run(run_dir: Path):
    """读取账本与决策：返回 (universe, acct, ret7d_facts, dec, init_cash)。"""
    universe = None
    acct = {}
    ret7d = []   # 保留完整事实（含 expires/replaces），按时点聚合时才能排除过期/被更正的旧值
    summary_p = run_dir / 'summary.json'
    summary = json.loads(summary_p.read_text(encoding='utf-8')) if summary_p.exists() else {}
    first_acct_eq = None
    with _open_jsonl(run_dir / 'ledger.jsonl') as fh:
        for line in fh:
            if not line.strip():
                continue
            e = json.loads(line)
            k = e['kind']; d = e['data']
            if k == 'OPEN':
                universe = list(d['cfg']['universe'])
            elif k == 'UNIVERSE':
                universe = list(d['universe'])
            elif k == 'ACCOUNT':
                day = d['as_of'] // 24 - 1
                acct[day] = d
                if first_acct_eq is None and d.get('equity') is not None:
                    first_acct_eq = float(d['equity'])
            elif k == 'FACT' and d.get('metric') == 'ret7d_closed':
                ret7d.append(dict(id=d['id'], subject=d['subject'], value=d['value'],
                                  available=d['available'], expires=d.get('expires'),
                                  replaces=d.get('replaces')))
    init_cash = float(summary.get('init_cash') or first_acct_eq or 1000.0)
    dec = {}
    with _open_jsonl(run_dir / 'decisions.jsonl') as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('rejected'):
                continue   # 被引擎拒收的决策没有真正执行，不能进对照
            if r['action'] == 'publish' and r.get('target') is not None:
                dec[r['day']] = r['target']
    return universe, acct, ret7d, dec, init_cash


def live_ret7d(facts, tick):
    """tick 时刻有效的 ret7d：已可用、未被更正覆盖、未过期，按标的取最新一条。"""
    known = [f for f in facts if f['available'] <= tick]
    replaced = {f['replaces'] for f in known if f.get('replaces')}
    out = {}
    for f in sorted(known, key=lambda f: (f['available'], f['id'])):
        if f['id'] in replaced:
            continue
        if f.get('expires') is not None and tick >= f['expires']:
            continue
        out[f['subject']] = float(f['value'])
    return out


def rank_top(universe, r7, n):
    cand = sorted(((s, r7[s]) for s in (universe or []) if s in r7), key=lambda x: (-x[1], x[0]))
    return [s for s, _ in cand[:n]]


def transform(mode, universe, ret7d, day, tg):
    # 过滤 weight <= 0 的条目，防止 0 权标的污染等权分母与 rank_eq 数量
    pos_tg = [t for t in (tg or []) if float(t.get('weight') or 0.0) > 0.0]
    n = len(pos_tg)
    if n == 0:
        return []
    W = min(1.0, sum(float(t['weight']) for t in pos_tg))
    if mode == 'ai':
        return [dict(symbol=t['symbol'], weight=float(t['weight'])) for t in pos_tg]
    if mode == 'ai_eq':
        w = math.floor(W * 1_000_000 / n) / 1_000_000
        return [dict(symbol=t['symbol'], weight=w) for t in pos_tg]
    if mode == 'rank_eq':
        tick = (day + 1) * 24
        syms = rank_top(universe, live_ret7d(ret7d, tick), n)
        if not syms:
            return []
        # 当可用标的 m < n 时按 len(syms) 均分，保持总敞口严格等于 W（向下取整防超 1.0）
        w = min(1.0, math.floor(W * 1_000_000 / len(syms)) / 1_000_000)
        return [dict(symbol=s, weight=w) for s in syms]
    raise ValueError(mode)


def replay(mode, universe, acct, ret7d, dec, init_cash=1000.0):
    days = sorted(acct)
    cash, pos, pending = init_cash, {}, []
    fees = 0.0; trades = 0; equity = init_cash; broker_errors = []
    for d in days:
        prices = {k: float(v) for k, v in (acct[d].get('prices') or {}).items()}
        stale = set(acct[d].get('stale_prices') or [])
        for ob in [x for x in pending if x['due_day'] == d]:
            carry = []
            sells = [o for o in ob['orders'] if o['side'] == 'sell']
            buys = [o for o in ob['orders'] if o['side'] != 'sell']
            for o in sells:
                s = o['symbol']
                if s in stale or s not in prices or prices[s] <= 0:
                    carry.append(dict(o))
                    continue
                px = prices[s]; q = min(float(o['qty']), pos.get(s, 0.0))
                if q <= 0:
                    continue
                f = q * px * FEE; fees += f; trades += 1
                cash += q * px - f
                pos[s] = round(pos.get(s, 0.0) - q, 8)
                if pos[s] <= 1e-9:
                    pos.pop(s, None)
            tradable_buys = []
            for o in buys:
                s = o['symbol']
                if s in stale or s not in prices or prices[s] <= 0:
                    carry.append(dict(o))
                    continue
                q = float(o['qty'])
                if q > 0:
                    tradable_buys.append((s, prices[s], q))
            total_buy_cost = sum(q * px * (1.0 + FEE) for _, px, q in tradable_buys)
            buy_scale = (cash / total_buy_cost) if (total_buy_cost > cash > 0) else (0.0 if cash <= 0 else 1.0)
            for s, px, q in tradable_buys:
                sq = math.floor(q * buy_scale * 1e6) / 1e6
                if sq * px * (1.0 + FEE) > cash:
                    sq = math.floor(cash / (px * (1.0 + FEE)) * 1e6) / 1e6
                if sq <= 0:
                    continue
                f = sq * px * FEE; fees += f; trades += 1
                cash -= sq * px + f
                pos[s] = round(pos.get(s, 0.0) + sq, 8)
            pending.remove(ob)
            if carry:
                pending.append(dict(due_day=d + 1, orders=carry))
        equity = round(cash + sum(q * prices.get(s, 0.0) for s, q in pos.items()), 6)
        if d in dec:
            tgt = transform(mode, universe, ret7d, d, dec[d])
            res = compute_orders(tgt, dict(cash=cash, positions=dict(pos), prices=prices, equity=equity), fee=FEE)
            if res.get('errors'):
                broker_errors.append(dict(day=d, errors=res['errors']))
            else:
                # 与 simworld.py 同口径：新合法目标取代旧顺延挂单
                pending.clear()
                if res['orders']:
                    pending.append(dict(due_day=d + 1, orders=res['orders']))
    out = dict(final=round(equity, 2), total_pct=round((equity / init_cash - 1) * 100, 2) if init_cash > 0 else 0.0,
               fees=round(fees, 2), trades=trades)
    if broker_errors:
        out['broker_errors'] = broker_errors
    return out


def build_report(run_dir):
    rdir = Path(run_dir)
    universe, acct, ret7d, dec, init_cash = load_run(rdir)
    out = {m: replay(m, universe, acct, ret7d, dec, init_cash) for m in ('ai', 'ai_eq', 'rank_eq')}
    # 统一正向口径：正值表示 AI 优于对照基线（ai - eq、ai_eq - rank_eq），同时保留 equal_minus_ai 便于对照旧日志
    ai_minus_eq = round(out['ai']['final'] - out['ai_eq']['final'], 2)
    extra = {}
    ov_p = rdir / 'overlay_audit.jsonl'
    if ov_p.exists():
        mod_counts: dict[str, int] = {}
        for line in ov_p.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for m in (rec.get('modifications') or []):
                mod_counts[m] = mod_counts.get(m, 0) + 1
        extra = dict(weights_source='post_overlay', overlay_mod_counts=mod_counts)
    return dict(run=str(run_dir),
                weight_ability=dict(ai_weights=out['ai']['final'], equal_weights=out['ai_eq']['final'],
                                    diff=ai_minus_eq, ai_minus_equal=ai_minus_eq,
                                    equal_minus_ai=round(out['ai_eq']['final'] - out['ai']['final'], 2)),
                selection_ability=dict(ai_picks=out['ai_eq']['final'], rank7_picks=out['rank_eq']['final'],
                                       diff=round(out['ai_eq']['final'] - out['rank_eq']['final'], 2)),
                portfolios=out, **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    if not run_dir.is_absolute() and not run_dir.exists():
        run_dir = ROOT / run_dir
    report = build_report(run_dir)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if a.write:
        (run_dir / 'ablation.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
        print('wrote', run_dir / 'ablation.json')


if __name__ == '__main__':
    main()
