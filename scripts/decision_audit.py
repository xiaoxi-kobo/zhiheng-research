"""Per-symbol decision audit: previous weight -> AI target weight -> cited facts -> rejudge_if.

Reads decisions.jsonl + ledger.jsonl (ACCOUNT / FACT / PLAN) of a finished run. No model calls.

Usage: python scripts/decision_audit.py <run_dir> [--day D] [--limit N] [--write]
Writes <run_dir>/decision_audit.jsonl when --write is given.
"""
from __future__ import annotations
import argparse, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _open_jsonl(base_path: Path):
    """兼容读取普通 .jsonl 与压缩 .jsonl.gz。"""
    if base_path.exists():
        return open(base_path, encoding='utf-8')
    gz = base_path.with_name(base_path.name + '.gz')
    if gz.exists():
        return gzip.open(gz, 'rt', encoding='utf-8')
    raise FileNotFoundError(f'missing {base_path} (and {gz})')


def load(run_dir: Path):
    acct = {}       # day -> ACCOUNT data
    facts = {}      # id -> FACT data
    plans_by_day: dict[int, list[tuple[int, dict]]] = {}  # day -> [(seq, PLAN data), ...]
    last_day = None   # 最近一次 ACCOUNT 的模拟日；PLAN 缺 account_as_of 时用它回退归属
    with _open_jsonl(run_dir / 'ledger.jsonl') as fh:
        for line in fh:
            if not line.strip():
                continue
            e = json.loads(line)
            seq = int(e.get('seq') or 0)
            k = e['kind']; d = e['data']
            if k == 'ACCOUNT':
                last_day = d['as_of'] // 24 - 1
                acct[last_day] = d
            elif k == 'FACT':
                facts[d['id']] = d
            elif k == 'PLAN':
                ao = d.get('account_as_of')
                pday = ao // 24 - 1 if ao is not None else last_day
                if pday is not None:
                    plans_by_day.setdefault(pday, []).append((seq, d))
    with _open_jsonl(run_dir / 'decisions.jsonl') as fh:
        dec = [r for r in (json.loads(l) for l in fh if l.strip()) if not r.get('rejected')]   # 跳过被拒收的决策
    return acct, facts, plans_by_day, dec


def _match_plan(plans_list: list[tuple[int, dict]], dec_seq: int | None) -> dict:
    """按事件 seq 将决策配对到紧邻其前的那一条 PLAN（解决同日多笔 publish 错绑末条 PLAN）。"""
    if not plans_list:
        return {}
    if dec_seq is None:
        return plans_list[-1][1]
    prior = [p for sq, p in plans_list if sq <= dec_seq]
    return prior[-1] if prior else plans_list[0][1]


def audit(run_dir: Path, eps=0.005):
    rdir = Path(run_dir)
    acct, facts, plans_by_day, dec = load(rdir)
    # 若存在 overlay_audit.jsonl，按 as_of 关联最近一次有效 publish 的改写标签
    ov_by_asof: dict[int, list[str]] = {}
    ov_p = rdir / 'overlay_audit.jsonl'
    if ov_p.exists():
        for line in ov_p.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get('final_action') == 'publish' and rec.get('as_of') is not None:
                ov_by_asof[int(rec['as_of'])] = list(rec.get('modifications') or [])
    rows = []
    for r in dec:
        if r['action'] != 'publish' or r.get('target') is None:
            continue
        d = r['day']
        a = acct.get(d)
        if not a:
            continue
        prices = a.get('prices') or {}
        positions = a.get('positions') or {}
        eq = float(a.get('equity') or 0)
        prev = {s: (float(q) * float(prices.get(s, 0) or 0) / eq if eq else 0.0)
                for s, q in positions.items()}
        tgt = {t['symbol']: float(t['weight']) for t in r['target']}
        ev = [facts.get(i) for i in (r.get('evidence') or [])]
        ev = [x for x in ev if x]
        plan = _match_plan(plans_by_day.get(d) or [], r.get('seq'))
        order_by_sym = {}
        for o in ((plan.get('orders') or {}).get('orders') or []):
            order_by_sym[o['symbol']] = dict(side=o['side'], qty=o['qty'], est_price=o.get('est_price'),
                                             est_notional=o.get('est_notional'), est_fee=o.get('est_fee'))
        review_at = r.get('review_at')
        for s in sorted(set(prev) | set(tgt)):
            p = prev.get(s, 0.0); t = tgt.get(s, 0.0)
            held_qty = float(positions.get(s, 0) or 0)
            px_val = float(prices.get(s, 0) or 0)
            price_missing = held_qty > 0 and px_val <= 0
            # 缺价持仓清仓时 prev 虽算出 0.0，仍必须留痕并标出 price_missing=True
            if abs(t - p) <= eps and not (price_missing and t <= 0):
                continue
            own = [dict(metric=x['metric'], value=x['value'], id=x['id']) for x in ev if x.get('subject') == s]
            glob = [dict(metric=x['metric'], subject=x.get('subject'), value=x['value'], id=x['id'])
                    for x in ev if x.get('subject') != s]
            row = dict(day=d, date=r.get('date'), symbol=s, prev_weight=round(p, 4), target_weight=round(t, 4),
                       delta=round(t - p, 4), delta_usd=round((t - p) * eq, 2),
                       own_facts=own, global_facts_n=len(glob),
                       evidence_ids=list(r.get('evidence') or []),
                       order=order_by_sym.get(s),
                       why_better=r.get('why_better') or '',
                       rejudge_if=r.get('rejudge_if') or '',
                       review_at=review_at,
                       review_day=(review_at // 24 - 1) if review_at is not None else None,
                       reason=r.get('reason') or '',
                       decision_evidence_n=len(r.get('evidence') or []),
                       n_coins=len(tgt), target_W=round(sum(tgt.values()), 4),
                       cash_before=round(float(a.get('cash') or 0), 2),
                       equity=round(eq, 2),
                       plan_status=plan.get('status'), plan_selected=plan.get('selected'))
            if a.get('as_of') is not None and int(a['as_of']) in ov_by_asof:
                row['overlay_modifications'] = ov_by_asof[int(a['as_of'])]
            if price_missing:
                row['price_missing'] = True
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--day', type=int)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    if not run_dir.is_absolute() and not run_dir.exists():
        run_dir = ROOT / run_dir
    rows = audit(run_dir)
    if a.day is not None:
        rows = [x for x in rows if x['day'] == a.day]
    if a.limit:
        rows = rows[:a.limit]
    for x in rows:
        print(json.dumps(x, ensure_ascii=False))
    if a.write:
        out = run_dir / 'decision_audit.jsonl'
        out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
        print('wrote', out, len(rows))


if __name__ == '__main__':
    main()
