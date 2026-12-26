"""M2/M3 production runner: one mandate over Binance public spot data.

The kernel stays market-neutral; everything Binance-specific lives here (or in
`binance.py`). No trading account, no order placement, no keys.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import time

from .binance import BinanceSpotPublic, recompute_window_return
from .context import live_facts
from .contracts import Fact
from .engine import ResearchEngine
from .ledger import Ledger
from .model_budget import budget_from_config
from .planner import PolicyPlanner
from .research import SnapshotResearch

CST = timezone(timedelta(hours=8))
TICK_SECONDS = 3600


def cst(tick):
    return datetime.fromtimestamp(int(tick) * TICK_SECONDS, CST).strftime('%m-%d %H:%M')


def cst_date(tick):
    return datetime.fromtimestamp(int(tick) * TICK_SECONDS, CST).strftime('%Y-%m-%d')


def validate_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError('config must be an object')
    for key in ('universe', 'metric', 'sources', 'window_days', 'interval'):
        if key not in cfg:
            raise ValueError(f'config missing {key}')
    if (not isinstance(cfg['universe'], list) or not cfg['universe']
            or any(not isinstance(x, str) or not x.strip() for x in cfg['universe'])):
        raise ValueError('invalid universe')
    if not isinstance(cfg['metric'], str) or not cfg['metric'].strip():
        raise ValueError('invalid metric')
    if (not isinstance(cfg['sources'], list) or not cfg['sources']
            or any(not isinstance(x, str) or not x.strip() for x in cfg['sources'])):
        raise ValueError('invalid sources')
    if type(cfg['window_days']) is not int or cfg['window_days'] < 1:
        raise ValueError('window_days must be a positive integer')
    if cfg['interval'] not in ('1d', '4h', '1h'):
        raise ValueError('unsupported interval')
    rev_h = cfg.get('review_hours', 24)
    exp_h = cfg.get('expires_hours', 72)
    if isinstance(rev_h, bool) or isinstance(exp_h, bool) or int(rev_h) <= 0 or int(exp_h) <= 0:
        raise ValueError('review_hours/expires_hours must be positive')
    for int_k in ('slots', 'max_rounds', 'max_add'):
        if int_k in cfg:
            v = cfg[int_k]
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f'{int_k} must be a positive integer')
    if 'timeout' in cfg:
        tv = cfg['timeout']
        if isinstance(tv, bool) or not isinstance(tv, (int, float)) or float(tv) <= 0:
            raise ValueError('timeout must be positive')
    if 'context_bytes' in cfg:
        raise ValueError('context_bytes is derived from the model: set "model" (and optional "context_fraction") instead')
    if not isinstance(cfg.get('model'), str) or not cfg['model'].strip():
        raise ValueError('config missing model')
    frac = cfg.get('context_fraction', 0.25)
    if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0 < float(frac) <= 0.9:
        raise ValueError('context_fraction must be in (0, 0.9]')
    return cfg


def load_config(path):
    return validate_config(json.loads(Path(path).read_text(encoding='utf-8')))


def _safe_raw_path(raw_dir: Path, ref: str) -> Path:
    """将 fact['ref'] 映射到 raw_dir 下并严格防路径穿越/绝对路径逃逸。"""
    rel = (ref or '').split('#', 1)[0]
    p = Path(rel)
    if p.is_absolute():
        raise ValueError('absolute raw path forbidden')
    base = Path(raw_dir).resolve()
    target = (base / p).resolve()
    if not target.is_relative_to(base):
        raise ValueError('raw path escapes raw_dir')
    return target


def build_fact(obs, cfg, prev_id=None, *, day_label=None, ref_override=None, available_override=None):
    """Turn an adapter observation into a ledger Fact with a deterministic ID."""
    available = int(available_override) if available_override is not None else (int(obs['available_ms']) // (TICK_SECONDS * 1000))
    # 默认沿用协议契约：ID 中的日期为可见日 available_ms 对应的 UTC 日期（见 test_simworld_label.py）；strict_anon 可传入虚拟日
    day = str(day_label) if day_label is not None else datetime.fromtimestamp(int(obs['available_ms']) / 1000, timezone.utc).strftime('%Y-%m-%d')
    fid = f"ret{obs['window']}d:{obs['symbol']}:{day}"
    ref = str(ref_override) if ref_override is not None else f"{obs['raw_ref']}#close"
    return Fact(
        id=fid, subject=obs['symbol'], metric=cfg['metric'], value=format(obs['value'], 'f'),
        source=cfg['sources'][0], ref=ref, available=available,
        expires=available + int(cfg.get('expires_hours', 72)),
        replaces=prev_id if prev_id and prev_id != fid else None)


def _live_id(log, subject, metric, *, exclude_id=None):
    """查找可被新事实取代的上一条活跃事实 ID；若 exclude_id 已存在则复用其原 replaces 保证幂等。"""
    view = log.view_readonly() if hasattr(log, 'view_readonly') else log.view()
    if exclude_id is not None and exclude_id in view['facts']:
        return view['facts'][exclude_id].get('replaces')
    facts = [f for f in live_facts(view).values()
             if f['subject'] == subject and f['metric'] == metric and f['id'] != exclude_id]
    if not facts:
        return None
    return sorted(facts, key=lambda f: (f['available'], f['id']))[-1]['id']


def _fact_id_for_obs(obs):
    day = datetime.fromtimestamp(int(obs['available_ms']) / 1000, timezone.utc).strftime('%Y-%m-%d')
    return f"ret{obs['window']}d:{obs['symbol']}:{day}"


def make_readers(adapter, log, cfg, raw_dir, now_ms_fn=None):
    research = SnapshotResearch(log, raw_dir)

    async def market(ticket, report):
        obs = await asyncio.to_thread(
            adapter.window_return, ticket['subject'], interval=cfg['interval'],
            window=int(cfg['window_days']), now_ms=(now_ms_fn() if now_ms_fn else None))
        fid = _fact_id_for_obs(obs)
        report(build_fact(obs, cfg, _live_id(log, obs['symbol'], cfg['metric'], exclude_id=fid)))

    async def coverage(ticket, report):
        result = research.investigate(question=ticket['question'], scope=[ticket['subject']],
                                       snapshot_ref=None, allowed_sources=cfg['sources'])
        if result['status'] != 'ok':
            raise RuntimeError(f"evidence verification failed: {result['gaps']}")

    return {'market': market, 'coverage': coverage}


def _plan_core(plan):
    """Decision-level view: a daily re-ranking of the same winners is not a change."""
    ranked = (plan or {}).get('ranked') or []
    backup = ranked[1]['subject'] if len(ranked) > 1 else None
    return dict(status=(plan or {}).get('status'), selected=(plan or {}).get('selected'),
                backup=backup, gaps=dict((plan or {}).get('gaps') or {}),
                ties=list((plan or {}).get('ties') or []))


def _live_stats(view, metric):
    live = [f for f in live_facts(view).values() if f['metric'] == metric]
    subjects = {f['subject'] for f in live}
    latest = max((f['available'] for f in live), default=None)
    return live, subjects, latest


def run_once(*, config, db, raw_dir=None, adapter=None, clock=None, fetch=True):
    cfg = validate_config(config)
    clock = clock or time.time
    db = Path(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(raw_dir) if raw_dir else db.parent / 'raw'
    if adapter is None:
        adapter = BinanceSpotPublic(
            raw_dir, base_url=cfg.get('base_url', 'https://data-api.binance.vision'),
            timeout=float(cfg.get('timeout', 15)), clock=clock)
    now_tick = int(clock() // TICK_SECONDS)
    log = Ledger(db)
    try:
        view = log.view()
        if view['cfg']:
            if view['cfg'].get('metric') != cfg['metric']:
                raise ValueError('existing mandate uses a different metric')
            if sorted(view['cfg'].get('sources') or []) != sorted(cfg['sources']):
                raise ValueError('existing mandate uses different sources')
        engine = ResearchEngine(
            log, PolicyPlanner(review_hours=int(cfg.get('review_hours', 24)),
                               max_add=int(cfg.get('max_add', 8))),
            make_readers(adapter, log, cfg, raw_dir, now_ms_fn=lambda: int(clock() * 1000)),
            slots=int(cfg.get('slots', 3)), timeout=float(cfg.get('timeout', 20)),
            context_bytes=budget_from_config(cfg)['budget_bytes'])
        if not view['cfg']:
            engine.open(universe=cfg['universe'], metric=cfg['metric'], sources=cfg['sources'], tick=now_tick)
        engine.recover()
        view = log.view()
        if now_tick < view['tick']:
            raise ValueError(f"clock must be monotone: {now_tick} < {view['tick']}")
        tick = now_tick
        if tick > view['tick']:
            engine.advance(tick)
        universe = list(log.view()['cfg']['universe'])
        plan_count_before = len(view['plans'])

        fetched, unavailable, errors = [], [], []
        if fetch:
            for symbol in universe:
                try:
                    obs = adapter.window_return(symbol, interval=cfg['interval'],
                                                window=int(cfg['window_days']),
                                                now_ms=int(clock() * 1000))
                except Exception as exc:  # missing data is a gap, not a zero
                    unavailable.append(dict(symbol=symbol, error=f'{type(exc).__name__}: {str(exc)[:160]}'))
                    continue
                fid = _fact_id_for_obs(obs)
                fact = build_fact(obs, cfg, _live_id(log, symbol, cfg['metric'], exclude_id=fid))
                try:
                    new = engine.ingest(fact)
                except ValueError as exc:
                    errors.append(dict(symbol=symbol, error=f'ingest rejected: {str(exc)[:160]}'))
                    continue
                fetched.append(dict(symbol=symbol, value=fact.value, id=fact.id,
                                    available=fact.available, new=bool(new)))

        state = asyncio.run(engine.run(rounds=int(cfg.get('max_rounds', 32))))
        plans = state['plans']
        plan = plans[-1] if plans else None
        new_plan = len(plans) > plan_count_before
        if new_plan:
            older = plans[-2] if len(plans) > 1 else None
            changed = older is None or _plan_core(plan) != _plan_core(older)
        else:
            older, changed = plan, False
        live, subjects, latest = _live_stats(state, cfg['metric'])
        ranked = []
        if plan:
            for row in plan.get('ranked', []):
                ranked.append(dict(subject=row['subject'], pct=round(float(row['value']) * 100, 4),
                                   evidence=list(row.get('evidence', []))))
        result = dict(
            name=cfg.get('name') or cfg['metric'], metric=cfg['metric'],
            window_days=cfg['window_days'], interval=cfg['interval'],
            as_of_tick=tick, as_of_cst=cst(tick),
            data_through=(datetime.fromtimestamp(latest * TICK_SECONDS - 1, timezone.utc).strftime('%Y-%m-%d')
                          if latest else None),
            universe=len(universe), covered=len(subjects),
            unavailable=unavailable, errors=errors,
            fetched=len(fetched), new_facts=sum(1 for x in fetched if x['new']),
            plan=plan, status=(plan or {}).get('status'), selected=(plan or {}).get('selected'),
            backup=(plan['ranked'][1]['subject'] if plan and len(plan.get('ranked', [])) > 1 else None),
            ranked=ranked, gaps=(plan or {}).get('gaps') or {},
            new_plan=bool(new_plan), changed=bool(changed),
            previous=(dict(status=older.get('status'), selected=older.get('selected'),
                           backup=(older['ranked'][1]['subject']
                                   if older and len(older.get('ranked', [])) > 1 else None),
                           gaps=older.get('gaps') or {}, snapshot=older.get('snapshot'))
                      if older else None),
            revision=state['rev'], plans_total=len(plans),
            review_at_tick=state.get('review_at'),
            review_at_cst=cst(state['review_at']) if state.get('review_at') else None,
            jobs={k: j['state'] for k, j in state['jobs'].items()},
        )
        return result
    finally:
        log.close()


def verify_ledger(db, raw_dir=None, revision=None):
    log = Ledger(db)
    try:
        view = log.view(revision)
        raw_dir = Path(raw_dir) if raw_dir else Path(db).parent / 'raw'
        rows, bad = [], []
        for fact in live_facts(view).values():
            if not fact['ref'].startswith('klines/'):
                continue
            try:
                raw = _safe_raw_path(raw_dir, fact['ref'])
                rec = recompute_window_return(raw)
                ok = Decimal(str(rec['value'])) == Decimal(str(fact['value']))
                stored, got = fact['value'], str(rec['value'])
            except Exception as exc:
                ok, stored, got = False, fact['value'], f'error: {type(exc).__name__}'
            row = dict(fact=fact['id'], subject=fact['subject'], ok=ok, stored=stored, recomputed=got)
            rows.append(row)
            if not ok:
                bad.append(row)
        return dict(revision=view['rev'], checked=len(rows), ok=not bad, mismatches=bad, rows=rows)
    finally:
        log.close()


def _pct(v):
    return f"{float(v) * 100:+.2f}%"


def summary_text(result):
    lines = [f"知衡 · {result.get('name')}"]
    line = (f"{result['interval']} {result['window_days']} 日已收盘涨幅"
            f"（数据截至 {result.get('data_through')} UTC 日线）· {result['as_of_cst']} CST")
    lines.append(line)
    lines.append(f"覆盖 {result['covered']}/{result['universe']} · 状态 {result.get('status') or '未发布'}")
    if result.get('selected'):
        sel = next((r for r in result['ranked'] if r['subject'] == result['selected']), None)
        lines.append(f"优选 {result['selected']}" + (f" {_pct(sel['pct'] / 100)}" if sel else ""))
    else:
        lines.append("优选 暂无（undetermined）")
    if result.get('backup'):
        bk = next((r for r in result['ranked'] if r['subject'] == result['backup']), None)
        lines.append(f"最强备选 {result['backup']}" + (f" {_pct(bk['pct'] / 100)}" if bk else ""))
    top = ", ".join(f"{r['subject']} {r['pct']:+.2f}%" for r in result['ranked'][:3])
    if top:
        lines.append(f"前三 {top}")
    if result.get('gaps'):
        lines.append("缺口 " + ", ".join(f"{k}:{v}" for k, v in result['gaps'].items()))
    if result.get('unavailable'):
        lines.append("取数失败 " + ", ".join(x['symbol'] for x in result['unavailable'][:5]))
    if result.get('errors'):
        lines.append("入板被拒 " + ", ".join(x['symbol'] for x in result['errors'][:5]))
    if result.get('new_plan'):
        prev = result.get('previous') or {}
        if not prev:
            lines.append("首次发布")
        else:
            diffs = []
            if prev.get('selected') != result.get('selected'):
                diffs.append(f"优选 {prev.get('selected')} → {result.get('selected')}")
            if prev.get('status') != result.get('status'):
                diffs.append(f"状态 {prev.get('status')} → {result.get('status')}")
            if prev.get('backup') != result.get('backup'):
                diffs.append(f"最强备选 {prev.get('backup')} → {result.get('backup')}")
            if (prev.get('gaps') or {}) != (result.get('gaps') or {}):
                diffs.append("缺口变化")
            lines.append("较上轮 " + ("；".join(diffs) if diffs else "结论不变"))
    if result.get('review_at_cst'):
        lines.append(f"下次复核 {result['review_at_cst']} CST 或新日线收盘")
    return "\n".join(lines)


def result_json(result):
    return json.dumps(result, ensure_ascii=False, sort_keys=True)
