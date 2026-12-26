"""楚门的股市：让引擎（含 AI planner）在截断的真实历史里自己跑，并对每次行为留全量日志。

每个交易日 d（收盘后，tick=(d+1)*24）：
  1. 先结算昨天挂的单（按 close[d] 成交；可设 fill_ratio 做部分成交）
  2. 生成 ACCOUNT 快照（现金/持仓/价格/权益/未成交订单/as_of）写进账本 → planner 能看到账户
  3. work 取数（SimMarket 只给 close<=d 的 K 线）→ ingest Fact
  4. engine.run() → planner 给出 Decision（AI 或规则）；publish 带 target 权重 + why_better + evidence + rejudge_if
  5. 程序按 target 与账户算 orders（broker.compute_orders）；有新 PLAN 即次日按 close 成交
  6. 记录全部日志：账本事件、每日权益、成交回执、planner 决策
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import statistics as st
import tempfile
import threading
import uuid

from .context import live_facts
from .contracts import Fact
from .interventions import (
    apply_price_paths,
    anonymize,
    make_fake_coins,
    normalize_strict_series,
    sanitize_strict_texts,
    scale_qvol_by_paths,
    synthetic_news,
)
from .engine import ResearchEngine
from .ledger import Ledger
from .runner import build_fact, _live_id

QUANT = Decimal('0.00000001')
DAY_MS = 86_400_000
FEE = 0.001
MIN_CARRY_NOTIONAL = 10.0
ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = (ROOT / 'data') if (ROOT / 'data').exists() else (ROOT.parent / 'data')
_INIT_DATA_DIR = Path(os.environ.get('CHUMEN_DATA', str(_DEFAULT_DATA_DIR)))
DATA_DIR = _INIT_DATA_DIR
_WORKER_LOG_LOCK = threading.Lock()


def get_data_dir() -> Path:
    """动态解析数据目录：若测试显式改写了模块级 DATA_DIR 则尊重之，否则实时读取 CHUMEN_DATA。"""
    if DATA_DIR != _INIT_DATA_DIR:
        return Path(DATA_DIR)
    env_dir = os.environ.get('CHUMEN_DATA')
    return Path(env_dir) if env_dir else _DEFAULT_DATA_DIR


class SimMarket:
    def __init__(self, closes, raw_dir=None):
        self.closes = closes
        self.raw_dir = Path(raw_dir) if raw_dir is not None else None
        self.now_ms = None

    def window_return(self, symbol, *, interval='1d', window=7, now_ms=None):
        now = int(now_ms if now_ms is not None else self.now_ms)
        d = now // DAY_MS - 1
        c = self.closes.get(symbol)
        # 按实际有行情的交易日滑窗（7x24 下与日历日一致，且天然兼容 5x24 休市市场）
        if not c or d not in c or float(c[d]) <= 0:
            raise RuntimeError(f'{symbol}: no data at day {d}')
        ks = sorted(k for k in c if k <= d and float(c[k]) > 0)[-(window + 1):]
        if len(ks) < window + 1:
            raise RuntimeError(f'{symbol}: no data at day {d}')
        rows = []
        for day in ks:
            close = c[day]
            rows.append([day * DAY_MS, close, close, close, close, '0', (day + 1) * DAY_MS - 1])
        first, last = Decimal(rows[0][4]), Decimal(rows[-1][4])
        if first <= 0 or last <= 0:
            raise RuntimeError(f'{symbol}: non-positive close at day {d}')
        body = json.dumps(rows, separators=(',', ':'), sort_keys=True)
        meta = dict(symbol=symbol, interval=interval, window=window, end_time=(d + 1) * DAY_MS - 1,
                    request_url=f'sim://{symbol}', fetched_at_ms=now)
        rel = f'klines/{symbol}-1d-{(d + 1) * DAY_MS - 1}.json'
        if self.raw_dir is not None:
            target = self.raw_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                # 临时文件名附加 PID + UUID，避免同进程并发线程写同一 kline 文件相互踩踏
                tmp = target.with_name(f'{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp')
                tmp.write_text(json.dumps(dict(meta=meta, sha256=sha256(body.encode()).hexdigest(),
                                               response=rows), ensure_ascii=False, sort_keys=True),
                               encoding='utf-8')
                os.replace(tmp, target)
        return dict(symbol=symbol, interval=interval, window=window, end_time=meta['end_time'],
                    window_start_ms=rows[0][0], window_end_ms=rows[-1][6],
                    available_ms=rows[-1][6] + 1, first_close=str(first), last_close=str(last),
                    value=(last / first - 1).quantize(QUANT), raw_ref=rel, request_url=meta['request_url'])


def load_closes(universe):
    out = {}
    ddir = get_data_dir()
    for sym in universe:
        rows = json.loads((ddir / 'eval' / f'klines-{sym}.json').read_text(encoding='utf-8'))['rows']
        out[sym] = {int(r[0]) // DAY_MS: r[4] for r in rows}
    return out


def _universe_at(closes, day):
    return [
        s for s in closes
        if any(day - 30 < k <= day and float(closes[s][k]) > 0 for k in closes[s])
        and sum(1 for k in closes[s] if k <= day and float(closes[s][k]) > 0) >= 8
    ]


def _apply_shock(closes, shock):
    """在匿名化前将 scenario['shock'] 施加到 closes。"""
    for sym, rules in (shock or {}).items():
        if sym not in closes:
            continue
        for day_s, mult in (rules or {}).items():
            day = int(day_s)
            m = float(mult)
            for d in list(closes[sym]):
                if d >= day:
                    closes[sym][d] = str(max(1e-8, float(closes[sym][d]) * m))


def _strip_tampered_real_news(rows, tampered_from: dict[str, int], hits_fn):
    """剥离被 price_paths 篡改的标的在干预日及之后的真实历史新闻/Reddit，避免旧闻与改价公然冲突。"""
    if not tampered_from:
        return rows
    t_syms = list(tampered_from)
    out = []
    for r in rows:
        if r.get('source') == 'synthetic':
            out.append(r)
            continue
        d_str = r.get('date')
        if not d_str:
            out.append(r)
            continue
        try:
            d_int = int(datetime.strptime(d_str, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()) // 86400
        except Exception:
            out.append(r)
            continue
        matched = hits_fn(r.get('title') or '', t_syms)
        if any(d_int >= tampered_from[s] for s in matched):
            continue
        out.append(r)
    return out


def _match_news_query(query: str, text: str, subject: str) -> bool:
    """支持 OR 逻辑分组、多词空格 AND 及引号短语的新闻检索匹配器。"""
    q = (query or '').strip()
    if not q:
        return True
    hay = f'{text} {subject}'.lower()
    # 先按 OR（独立词或 |）拆成析取分支；任一分支命中即通过
    branches = [b.strip() for b in re.split(r'\s+OR\s+|\s*\|\s*', q, flags=re.I) if b.strip()]
    if not branches:
        return True
    for br in branches:
        # 提取引号短语与独立词项
        phrases = re.findall(r'"([^"]+)"', br)
        rem = re.sub(r'"[^"]+"', ' ', br)
        tokens = [t.strip('()[]').lower() for t in rem.split() if t.strip('()[]') and t.upper() not in ('AND', 'NOT')]
        terms = [p.lower() for p in phrases if p.strip()] + tokens
        if not terms:
            continue
        if all(t in hay for t in terms):
            return True
    return False


def _serialize_worker_report(d: dict, max_len: int = 1000) -> str:
    """结构化收缩 worker 报告，100% 保证落盘为合法 JSON 且不超过 Fact.value 长度上限。"""
    ans = str(d.get('answer') or '')
    conf = str(d.get('confidence') or '')[:16]
    findings = [str(x) for x in (d.get('findings') or [])][:4]
    ev = [str(x)[:120] for x in (d.get('evidence') or [])][:10]
    cav = str(d.get('caveats') or '')

    def pack():
        return json.dumps(dict(answer=ans, confidence=conf, findings=findings,
                               evidence=ev, caveats=cav), ensure_ascii=False)

    val = pack()
    if len(val) <= max_len:
        return val
    # 逐级收缩字段：先收 caveats / findings / evidence，最后收 answer
    for cav_lim, find_cnt, find_lim, ev_cnt, ev_lim, ans_lim in (
        (120, 3, 100, 8, 80, 320),
        (80, 2, 80, 5, 64, 260),
        (0, 1, 60, 3, 64, 220),
        (0, 0, 0, 2, 48, 180),
        (0, 0, 0, 0, 0, 120),
    ):
        cav = cav[:cav_lim]
        findings = [x[:find_lim] for x in findings[:find_cnt]]
        ev = [x[:ev_lim] for x in ev[:ev_cnt]]
        ans = ans[:ans_lim]
        val = pack()
        if len(val) <= max_len:
            return val
    # 极端情况（含大量转义字符）：保证返回合法 JSON
    return json.dumps(dict(answer=ans[:80], confidence=conf[:8], truncated=True), ensure_ascii=False)[:max_len]


def build_world(closes, universe, scenario=None, *, seed=42, strict_anon: bool = False,
                macro_lag_days: int = 0, gnews_lag_days: int = 0, start_day: int | None = None,
                periods_per_year: int = 365, vol_floor_pct: float = 10.0):
    """按 scenario 篡改楚门的股市：深拷贝价格 -> shock/price_paths/假币 -> 剥离冲突旧闻 -> 合成新闻 -> 匿名化。"""
    from .worlddata import WorldData, _hits, _qvols
    scenario = scenario or {}
    # 入口深拷贝，防止跨场景复用同一 closes/universe 引发倍率指数叠乘污染
    closes = {s: dict(v) for s, v in closes.items()}
    universe = list(universe)

    d = WorldData.load(universe)
    news, reddit = list(d['news_rows']), list(d['reddit_rows'])
    if scenario.get('shock'):
        _apply_shock(closes, scenario.get('shock'))
    paths = scenario.get('price_paths') or []
    log = apply_price_paths(closes, paths)
    tampered_from = {p['symbol']: int(p['from_day']) for p in log}
    if tampered_from:
        news = _strip_tampered_real_news(news, tampered_from, _hits)
        reddit = _strip_tampered_real_news(reddit, tampered_from, _hits)

    fake_q = {}
    if scenario.get('fake_coins'):
        last_day = max(max(c) for c in closes.values())
        added, fake_q, flog = make_fake_coins(scenario['fake_coins'], closes, last_day, seed=seed)
        closes.update(added); log = log + flog
        universe = sorted(set(universe) | set(added))
    if scenario.get('synthetic_news'):
        syn = synthetic_news(log, seed=seed)
        news = news + syn
        log = [dict(x, synthetic_news=len(syn)) for x in log]

    qvol = _qvols(universe)
    scale_qvol_by_paths(qvol, paths)
    qvol.update(fake_q)

    mapping = None
    # strict_anon=True 自动启用匿名化与正文年份/月日/绝对高价脱敏，绝不静默降级裸奔
    if scenario.get('alias') or strict_anon:
        closes, news, reddit, universe, mapping = anonymize(closes, news, universe, reddit, seed=seed)
        # qvol 的 key 是真实币名，必须跟着 alias 重映射，否则 qv24_musd 全部生成不出来
        qvol = {mapping.get(k, k): v for k, v in qvol.items()}
        if strict_anon:
            closes, qvol = normalize_strict_series(closes, qvol, seed=seed)
            news, reddit = sanitize_strict_texts(news, reddit)

    w = WorldData(closes, universe, news_rows=news, reddit_rows=reddit,
                  macro=d['macro'], chain=d['chain'], fng=d['fng'], funding=d.get('funding'), qvol=qvol,
                  aliased=bool(mapping), btc_symbol=((mapping or {}).get('BTCUSDT') or 'BTCUSDT'),
                  macro_lag_days=macro_lag_days, gnews_lag_days=gnews_lag_days,
                  strict_anon=bool(strict_anon and mapping), start_day=start_day,
                  periods_per_year=periods_per_year, vol_floor_pct=vol_floor_pct)
    return w, dict(price_paths=log, alias=mapping, synthetic_news=bool(scenario.get('synthetic_news')),
                   strict_anon=bool(strict_anon and mapping), periods_per_year=periods_per_year,
                   vol_floor_pct=vol_floor_pct), closes, universe


async def run_world(closes, start_day, days, scenario=None, *, budget=400_000, planner=None, world=None,
                    timeout=30, verbose=False, init_cash=1000.0, log_dir=None, fill_ratio=1.0, worker=None,
                    fee: float = FEE):
    """逐日模拟入口。有 log_dir 时将原始行情留痕落至其下 sim_raw；无 log_dir 时跳过无用临时磁盘 IO 加速批量离线回测。"""
    raw_dir = (Path(log_dir) / 'sim_raw') if log_dir else None
    return await _run_world_impl(closes, start_day, days, scenario, budget=budget, planner=planner, world=world,
                                 timeout=timeout, verbose=verbose, init_cash=init_cash, log_dir=log_dir,
                                 fill_ratio=fill_ratio, worker=worker, raw_dir=raw_dir, fee=fee)


async def _run_world_impl(closes, start_day, days, scenario=None, *, budget=400_000, planner=None, world=None,
                          timeout=30, verbose=False, init_cash=1000.0, log_dir=None, fill_ratio=1.0, worker=None,
                          raw_dir=None, fee: float = FEE):
    from .worlddata import MACRO_WORDS, _hits
    closes = {s: dict(d) for s, d in closes.items()}
    # 若调用方绕过 build_world 直接传未加工 closes 与 shock，则在此兜底并同步 world.closes
    if scenario and scenario.get('shock') and world is None:
        _apply_shock(closes, scenario['shock'])
    orig_world_start = getattr(world, 'start_day', None) if world is not None else None
    if world is not None and getattr(world, 'strict_anon', False):
        world.start_day = int(start_day)
    events = (scenario or {}).get('events') or []
    ann_periods = max(1, int(getattr(world, 'periods_per_year', 365))) if world is not None else 365
    eff_fee = float(fee)

    market = SimMarket(closes, raw_dir)
    log = Ledger()
    try:
        if planner is None:
            raise ValueError('run_world 需要显式传入 planner（AI）；规则 planner 不用于实验')
        base_readers = {'market': None, 'coverage': None}
        if worker is not None:
            base_readers['disclosure'] = None   # 进 cfg['skills']，planner 才能开工单
        engine = ResearchEngine(log, planner, base_readers,
                                slots=3, timeout=timeout, context_bytes=budget, lenient=True, fee=eff_fee)
        universe = _universe_at(closes, start_day)
        metric = 'ret7d_closed'
        cfg = dict(universe=universe, metric=metric, sources=['sim-market', 'world'], window_days=7, interval='1d',
                   expires_hours=(120 if ann_periods < 300 else 72))
        # strict_anon 下将引擎内部时钟平移至相对起点（tick 从 0 起、D001 对应 tick=24），彻底杜绝 Unix 时间戳与公历日期泄露
        is_strict = bool(world is not None and getattr(world, 'strict_anon', False))
        tick_offset = (start_day * 24) if is_strict else 0
        day_offset = start_day if is_strict else 0
        init_tick = start_day * 24 - tick_offset
        engine.open(universe=universe, metric=metric, sources=['sim-market', 'world'], tick=init_tick)
        engine.advance(init_tick)

        def _date_of(dd):
            if is_strict:
                rel = dd - start_day + 1
                return f'D{rel:03d}' if rel >= 1 else f'D-{start_day - dd:03d}'
            return datetime.fromtimestamp(dd * 86400, timezone.utc).strftime('%Y-%m-%d')

        async def market_reader(ticket, report):
            obs = market.window_return(ticket['subject'], interval='1d', window=7, now_ms=market.now_ms)
            if is_strict:
                real_d = int(obs['available_ms']) // DAY_MS - 1
                day_lbl = _date_of(real_d)
                v_avail = int(obs['available_ms']) // (3600 * 1000) - tick_offset
                fid = f"ret{obs['window']}d:{obs['symbol']}:{day_lbl}"
                f = build_fact(obs, cfg, _live_id(log, obs['symbol'], metric, exclude_id=fid),
                               day_label=day_lbl, ref_override=f"sim://klines/{obs['symbol']}/{day_lbl}#close",
                               available_override=v_avail)
            else:
                day = datetime.fromtimestamp(int(obs['available_ms']) / 1000, timezone.utc).strftime('%Y-%m-%d')
                fid = f"ret{obs['window']}d:{obs['symbol']}:{day}"
                f = build_fact(obs, cfg, _live_id(log, obs['symbol'], metric, exclude_id=fid))
            if log.view()['facts'].get(f.id) is not None:
                return
            report(f)

        async def disclosure_reader(ticket, report):
            # 通用 worker：自带只读数据工具（按需取数）；所有工具只能看当前 sim 时点及之前的数据（无未来函数）
            import functools, time as _time
            s = log.view()
            tick = s['tick']
            today = (tick + tick_offset) // 24 - 1
            mem = s.get('memory') or {}
            trace, started = [], _time.time()
            # 直接从增量缓存视图 s['facts'] 快照，摆脱全表 log.events() 的 O(N^2) 开销
            _all_ev = [f for f in s['facts'].values() if f.get('available', 0) <= tick]
            _replaced = {f.get('replaces') for f in _all_ev if f.get('replaces')}
            facts_snap = [f for f in _all_ev if f['id'] not in _replaced]
            live_snap = list(live_facts(s).values())

            def _all_facts():
                return facts_snap

            def _live_facts():
                return live_snap

            def get_universe() -> str:
                """列出当前可研究的标的代码（匿名后的 symbol 列表）。无参数。"""
                return json.dumps(sorted(universe), ensure_ascii=False)

            def get_account() -> str:
                """当前账户：日期、权益、现金比例(%)、持仓权重(按市值)、历史峰值、当前回撤(%)。无参数。"""
                return json.dumps({k: mem.get(k) for k in ('date', 'equity', 'cash_pct', 'positions',
                                                           'peak_equity', 'drawdown_pct')}, ensure_ascii=False)

            def get_history(days: int = 30) -> str:
                """近 days 天账户每日摘要（day/date/equity/cash_pct/n_pos）、最近 8 次决策和最近 12 笔成交。days 取 1-60。"""
                days = max(1, min(int(days), 60))
                return json.dumps(dict(history=(mem.get('history') or [])[-days:],
                                       decisions_recent=mem.get('decisions_recent'),
                                       fills_recent=mem.get('fills_recent')), ensure_ascii=False)

            def get_market(symbol: str, lookback_days: int = 30) -> str:
                """查某 symbol 截至今日的日线行情：近 lookback_days 根收盘价（1-120）、1/7/30日涨跌幅(%)、30日年化波动(%)、回撤(%)、24h成交额及 fact id。"""
                c = closes.get(symbol)
                if not c:
                    return json.dumps(dict(error=f'unknown symbol {symbol}', universe=sorted(universe)), ensure_ascii=False)
                n = max(2, min(int(lookback_days), 120))
                # 内部至少取 max(n, 31) 根有效正收盘价，保证默认 lookback_days=30 也能准确算出 ret_30d_pct 与真实 30 日波动率
                all_ks = sorted(k for k in c if k <= today and float(c[k]) > 0)
                ks_calc = all_ks[-max(n, 31):]
                if len(ks_calc) < 2:
                    return json.dumps(dict(error='no data at this date'), ensure_ascii=False)
                px_calc = [float(c[k]) for k in ks_calc]
                ks_out = all_ks[-n:]
                px_out = [float(c[k]) for k in ks_out]

                def chg(m):
                    if len(px_calc) > m and px_calc[-1 - m] > 0:
                        return round((px_calc[-1] / px_calc[-1 - m] - 1) * 100, 2)
                    return None

                win30 = px_calc[-31:]
                rets30 = [win30[i] / win30[i - 1] - 1 for i in range(1, len(win30)) if win30[i - 1] > 0]
                vol30 = round(st.pstdev(rets30) * math.sqrt(ann_periods) * 100, 1) if len(rets30) > 2 else None
                peak, mdd = px_out[0], 0.0
                for x in px_out:
                    if x > 0:
                        peak = max(peak, x)
                        if peak > 0:
                            mdd = min(mdd, x / peak - 1)
                # 按 available 取最新一条 qv24_musd（避免 48h 有效期内误取昨天旧值）
                qv_facts = [f for f in _live_facts() if f.get('metric') == 'qv24_musd' and f.get('subject') == symbol]
                qv_facts.sort(key=lambda f: (f.get('available', 0), f.get('id', '')))
                qv = qv_facts[-1].get('value') if qv_facts else None
                qv_id = qv_facts[-1].get('id') if qv_facts else None
                return json.dumps(dict(symbol=symbol, as_of=_date_of(today), lookback_days=len(ks_out),
                                       closes=[[_date_of(k), px_out[i]] for i, k in enumerate(ks_out)],
                                       ret_1d_pct=chg(1), ret_7d_pct=chg(7), ret_30d_pct=chg(30),
                                       vol_30d_ann_pct=vol30, max_dd_pct=round(mdd * 100, 2),
                                       qv24_musd=qv, qv24_fact_id=qv_id), ensure_ascii=False)

            def search_news(query: str = '', subject: str = '', days: int = 7, limit: int = 20) -> str:
                """搜索新闻/帖子原文（支持多词 AND、OR 布尔检索与引号短语）：query 关键词(可空)、subject 标的(可空)、days 回溯(1-60)、limit 条数(1-40)。"""
                dnum, lim = max(1, min(int(days), 60)), max(1, min(int(limit), 40))
                cutoff = tick - dnum * 24
                rows = []
                for f in _all_facts():
                    if f.get('metric') not in ('news', 'macro_news', 'reddit'):
                        continue
                    if f['available'] < cutoff:
                        continue
                    if subject and f.get('subject') != subject:
                        continue
                    text = (f.get('value') or '')
                    if not _match_news_query(query, text, f.get('subject') or ''):
                        continue
                    rows.append(f)
                rows.sort(key=lambda f: (-f['available'], f['id']))
                out = [dict(id=f['id'], date=_date_of((f['available'] + tick_offset) // 24 - 1), subject=f.get('subject'),
                            metric=f.get('metric'), title=(f.get('value') or '')[:400], link=f.get('ref'))
                       for f in rows[:lim]]
                return json.dumps(dict(n_matched=len(rows), returned=len(out), items=out), ensure_ascii=False)

            def get_macro() -> str:
                """最新宏观快照：近 7 天最新的 fng / tvl_busd / stablecoin_busd / macro_* 事实（含 fact id 与值），以及最近 10 条宏观新闻标题。无参数。"""
                cut = tick - 7 * 24
                latest, mnews = {}, []
                # 查 _all_facts()（近 7 天未取代事实），兑现 docstring 近 7 天回溯承诺
                for f in _all_facts():
                    m = f.get('metric') or ''
                    if f['available'] < cut:
                        continue
                    if m == 'macro_news':
                        mnews.append(f)
                    elif m in ('fng', 'tvl_busd', 'stablecoin_busd') or 'macro' in m or m.startswith(('breadth_', 'mkt_')):
                        if m not in latest or f['available'] > latest[m]['available']:
                            latest[m] = f
                mnews.sort(key=lambda f: (-f['available'], f['id']))
                return json.dumps(dict(latest=[dict(id=f['id'], date=_date_of((f['available'] + tick_offset) // 24 - 1),
                                                    metric=f.get('metric'), subject=f.get('subject'),
                                                    value=f.get('value'), link=f.get('ref')) for f in latest.values()],
                                       macro_news=[dict(id=f['id'], date=_date_of((f['available'] + tick_offset) // 24 - 1),
                                                        title=(f.get('value') or '')[:300], link=f.get('ref'))
                                                   for f in mnews[:10]]), ensure_ascii=False)

            def get_fact(fact_id: str) -> str:
                """按 fact id 读取一条事实全文（只能读当前时点及之前可见且未被更正取代的事实）。"""
                for f in _all_facts():
                    if f.get('id') == fact_id:
                        return json.dumps(f, ensure_ascii=False)[:3000]
                return json.dumps(dict(error=f'fact {fact_id} not found (id 写错或该时点尚不可见)'), ensure_ascii=False)

            raw = [get_universe, get_account, get_history, get_market, search_news, get_macro, get_fact]
            wrapped = []
            for fn in raw:
                @functools.wraps(fn)
                def w(*a, _fn=fn, **k):
                    out = _fn(*a, **k)
                    trace.append(dict(tool=_fn.__name__,
                                      args={**{str(i): str(x)[:100] for i, x in enumerate(a)},
                                            **{kk: str(vv)[:100] for kk, vv in k.items()}},
                                      chars=len(out)))
                    return out
                wrapped.append(w)

            agent = worker(wrapped) if callable(worker) else worker
            msg = json.dumps(dict(ticket={k: ticket.get(k) for k in ('key', 'skill', 'subject', 'question', 'acceptance', 'requires')},
                                  today=mem.get('date')), ensure_ascii=False, sort_keys=True)
            res = await agent.run(msg)
            out = res.output
            d = out.model_dump() if hasattr(out, 'model_dump') else dict(out)
            val = _serialize_worker_report(d, max_len=1000)
            report(Fact(id=f"worker:{ticket['key']}:{ticket['subject']}:{tick}", subject=ticket['subject'],
                        metric='worker_report', value=val, source='world', ref=f"worker://{ticket['key']}",
                        available=tick, expires=tick + 48))
            if log_dir:
                Path(log_dir).mkdir(parents=True, exist_ok=True)
                rec_line = json.dumps(dict(today=mem.get('date'), tick=tick,
                                           ticket={k: ticket.get(k) for k in ('key', 'subject', 'question', 'acceptance')},
                                           tools=trace, answer=json.loads(val), ms=round((_time.time() - started) * 1000)),
                                      ensure_ascii=False) + '\n'
                with _WORKER_LOG_LOCK:
                    with open(Path(log_dir) / 'worker_calls.jsonl', 'a', encoding='utf-8') as fh:
                        fh.write(rec_line)

        readers = {'market': market_reader, 'coverage': market_reader}
        if worker is not None:
            readers['disclosure'] = disclosure_reader
        engine.readers = readers

        acct = dict(cash=float(init_cash), positions={}, prices={}, equity=float(init_cash),
                    open_orders=[], as_of=init_tick)
        pending, fills_log, daily_log, decisions_log = [], [], [], []
        last_known_price: dict[str, float] = {}
        fill_seq = 0

        for i in range(days):
            d = start_day + i
            tick = (d + 1) * 24 - tick_offset
            log_day = (d - day_offset) if is_strict else d
            disp_day = (d - day_offset + 1) if is_strict else d
            day_str = _date_of(d)

            # 全市场休市日（如 5x24 周末/法定假日）：全池无任何标的当日有有效行情，直接跳过并顺延挂单，不制造伪停牌清仓
            has_any_trade = any(
                d in closes.get(s, {}) and float(closes[s][d]) > 0
                for s in (set(universe) | set(acct['positions']))
            )
            if not has_any_trade:
                for ob in pending:
                    if ob['due_day'] == d:
                        ob['due_day'] = d + 1
                continue

            # 更新已知最新收盘价（供停牌/缺 K 线日盯市估值，防按 0.0 估值触发净值归零）
            for s in universe:
                if d in closes.get(s, {}):
                    px_v = float(closes[s][d])
                    if px_v > 0:
                        last_known_price[s] = px_v

            # 1) 结算今天到期的单（先卖后买；买单现金不足时按比例统一缩放；不可交易日顺延）
            for ob in [x for x in pending if x['due_day'] == d]:
                carry = []
                sells = [o for o in ob['orders'] if o['side'] == 'sell']
                buys = [o for o in ob['orders'] if o['side'] != 'sell']

                for o in sells:
                    sym = o['symbol']
                    px = float(closes[sym][d]) if d in closes.get(sym, {}) else 0.0
                    if px <= 0:
                        # 停牌/缺价日无法成交：保留挂单顺延，不静默蒸发
                        carry.append(dict(o))
                        continue
                    orig_qty = float(o['qty'])
                    avail_pos = float(acct['positions'].get(sym, 0.0))
                    want_qty = round(orig_qty * fill_ratio, 8)
                    actual_qty = min(want_qty, avail_pos)
                    if actual_qty > 0:
                        acct['cash'] += actual_qty * px - actual_qty * px * eff_fee
                        acct['positions'][sym] = round(avail_pos - actual_qty, 8)
                        if acct['positions'][sym] <= 1e-9:
                            acct['positions'].pop(sym, None)
                        fill_seq += 1
                        fills_log.append(dict(fill_id=fill_seq, day=log_day, date=day_str,
                                              plan_day=((ob['plan_day'] - day_offset) if is_strict else ob['plan_day']),
                                              symbol=sym,
                                              side='sell', qty=actual_qty, price=px, fee=round(actual_qty * px * eff_fee, 4),
                                              partial=fill_ratio < 1.0))
                    if fill_ratio < 1.0:
                        # 卖单余量不得超过剩余真实持仓，且过滤微尘残渣防无限空转
                        rem = min(round(orig_qty - actual_qty, 8), float(acct['positions'].get(sym, 0.0)))
                        if rem > 1e-9 and (rem * px >= MIN_CARRY_NOTIONAL or rem == float(acct['positions'].get(sym, 0.0))):
                            carry.append(dict(o, qty=rem))

                # 买单先计算当日总需现金，若不足则按统一比例缩放（避免字母序饿死靠后标的）
                tradable_buys = []
                for o in buys:
                    sym = o['symbol']
                    px = float(closes[sym][d]) if d in closes.get(sym, {}) else 0.0
                    if px <= 0:
                        carry.append(dict(o))
                        continue
                    orig_qty = float(o['qty'])
                    want_qty = round(orig_qty * fill_ratio, 8)
                    tradable_buys.append((o, sym, px, orig_qty, want_qty))

                total_buy_cost = sum(wq * px * (1 + eff_fee) for _, _, px, _, wq in tradable_buys if wq > 0)
                buy_scale = (acct['cash'] / total_buy_cost) if (total_buy_cost > acct['cash'] > 0) else (0.0 if acct['cash'] <= 0 else 1.0)
                for o, sym, px, orig_qty, want_qty in tradable_buys:
                    scaled_qty = math.floor(want_qty * buy_scale * 1e6) / 1e6
                    if scaled_qty * px * (1 + eff_fee) > acct['cash']:
                        scaled_qty = math.floor(acct['cash'] / (px * (1 + eff_fee)) * 1e6) / 1e6
                    actual_qty = max(0.0, scaled_qty)
                    if actual_qty > 0:
                        acct['cash'] -= actual_qty * px * (1 + eff_fee)
                        acct['positions'][sym] = round(acct['positions'].get(sym, 0.0) + actual_qty, 8)
                        fill_seq += 1
                        fills_log.append(dict(fill_id=fill_seq, day=log_day, date=day_str,
                                              plan_day=((ob['plan_day'] - day_offset) if is_strict else ob['plan_day']),
                                              symbol=sym,
                                              side='buy', qty=actual_qty, price=px, fee=round(actual_qty * px * eff_fee, 4),
                                              partial=fill_ratio < 1.0))
                    if fill_ratio < 1.0:
                        rem = round(orig_qty - actual_qty, 8)
                        if rem > 1e-9 and rem * px >= MIN_CARRY_NOTIONAL:
                            carry.append(dict(o, qty=rem))

                pending.remove(ob)
                if carry:
                    pending.append(dict(due_day=d + 1, plan_day=ob['plan_day'], orders=carry))

            # 2) 收盘盯市 + ACCOUNT 快照（缺价标的统一标出 stale_prices，同时拦住未持仓停牌币被买入）
            cur_prices = {}
            stale_prices = []
            for s in set(universe) | set(acct['positions']):
                if d in closes.get(s, {}) and float(closes[s][d]) > 0:
                    cur_prices[s] = float(closes[s][d])
                else:
                    stale_prices.append(s)
                    if s in last_known_price:
                        cur_prices[s] = last_known_price[s]
            acct['prices'] = cur_prices
            acct['stale_prices'] = sorted(stale_prices)
            acct['equity'] = round(acct['cash'] + sum(q * acct['prices'].get(s, 0.0)
                                                      for s, q in acct['positions'].items()), 6)
            acct['as_of'] = tick
            acct['open_orders'] = [dict(symbol=o['symbol'], side=o['side'], qty=o['qty'],
                                        due_day=((x['due_day'] - day_offset + 1) if is_strict else x['due_day']))
                                   for x in pending for o in x['orders']]
            log.add('ACCOUNT', dict(acct))
            if verbose:
                print(f'{day_str} equity={acct["equity"]:.2f} cash={acct["cash"]:.2f} pos={acct["positions"]}')

            # 3) 时钟 + 当日取数（批量事务写入降低 SQLite 逐条提交开销）
            market.now_ms = (d + 1) * DAY_MS
            with log.transaction():
                engine.advance(tick)
                for s in universe:
                    try:
                        obs = market.window_return(s, interval='1d', window=7, now_ms=market.now_ms)
                    except Exception:
                        continue
                    if is_strict:
                        fid = f"ret{obs['window']}d:{obs['symbol']}:{day_str}"
                        engine.ingest(build_fact(obs, cfg, _live_id(log, s, metric, exclude_id=fid),
                                                 day_label=day_str, ref_override=f"sim://klines/{s}/{day_str}#close",
                                                 available_override=tick))
                    else:
                        avail_day = datetime.fromtimestamp(int(obs['available_ms']) / 1000, timezone.utc).strftime('%Y-%m-%d')
                        fid = f"ret{obs['window']}d:{obs['symbol']}:{avail_day}"
                        engine.ingest(build_fact(obs, cfg, _live_id(log, s, metric, exclude_id=fid)))

                # 3b) 世界数据层（严格限定在当前活跃 universe 内计算指标，杜绝中途上市币污染全市场分母）
                if world is not None:
                    wf = world.facts(d, tick, active_universe=universe)
                    for f in wf:
                        try:
                            engine.ingest(Fact(**f))
                        except Exception as e:
                            if verbose:
                                print('skip fact', f.get('id'), e)
                    day_real = datetime.fromtimestamp(d * 86400, timezone.utc).strftime('%Y-%m-%d')
                    log.add('WORLD', dict(day=disp_day, date=day_str, facts=len(wf),
                                          fng=world.fng.get(d), news_today=len(world.news.get(day_real, []))))

            # 3c) 记忆快照：持仓权重 / 权益峰值与回撤 / 历史摘要 / 最近决策与成交 / 过滤后且合成置顶的旧新闻归档
            peak = max([init_cash] + [x['equity'] for x in daily_log] + [acct['equity']])
            eq_now = acct['equity']
            pweights = (
                {s: round(float(q) * acct['prices'].get(s, 0.0) / eq_now, 4)
                 for s, q in acct['positions'].items()
                 if float(q) > 0 and acct['prices'].get(s, 0.0) > 0}
                if eq_now > 0 else {}
            )
            hist = []
            for x in daily_log[-30:]:
                hist.append(dict(day=(x['day'] + 1 if is_strict else x['day']), date=x['date'], equity=round(x['equity'], 2),
                                 cash_pct=round(100.0 * x['cash'] / x['equity'], 1) if x['equity'] > 0 else None,
                                 n_pos=len(x['positions'])))
            recent_dec = [dict(day=(x['day'] + 1 if is_strict else x['day']), action=x.get('action'),
                               target=x.get('target'),
                               why_better=(x.get('why_better') or '')[:300],
                               reason=(x.get('reason') or '')[:200])
                          for x in decisions_log[-8:]]
            recent_fills = [dict(fill_id=x.get('fill_id'), day=(x['day'] + 1 if is_strict else x['day']),
                                 symbol=x['symbol'], side=x['side'],
                                 qty=x['qty'], price=x['price']) for x in fills_log[-12:]]
            archive = []
            for back in range(1, 15):
                dd = d - back
                key_real = datetime.fromtimestamp(dd * 86400, timezone.utc).strftime('%Y-%m-%d')
                rows = world.news.get(key_real, []) if world is not None else []
                # 仅归档与当前 universe 或宏观相关的新闻，且合成干预新闻置顶绝不被 [:25] 截断
                rel = []
                for idx_r, r in enumerate(rows):
                    t_txt = (r.get('title') or '').strip()
                    if not t_txt:
                        continue
                    is_syn = r.get('source') == 'synthetic'
                    if is_syn or _hits(t_txt, universe) or MACRO_WORDS.search(t_txt):
                        rel.append((0 if is_syn else 1, idx_r, t_txt[:140]))
                if rel:
                    rel.sort(key=lambda x: (x[0], x[1]))
                    archive.append(dict(day=_date_of(dd), n=len(rel), titles=[x[2] for x in rel[:25]]))
            bench = {}
            try:
                # 基准与策略 T+1 建仓对齐（以 start_day + 1 为基准起点，首日为 0.0）
                bench_base_day = start_day + 1
                per = {}
                if d >= bench_base_day:
                    for sym in universe:
                        cs = closes.get(sym) or {}
                        if bench_base_day in cs and d in cs and float(cs[bench_base_day]) > 0:
                            per[sym] = float(cs[d]) / float(cs[bench_base_day]) - 1
                else:
                    per = {sym: 0.0 for sym in universe}
                if per:
                    ew = sum(per.values()) / len(per)
                    mine = (eq_now / init_cash - 1) if init_cash > 0 else 0.0
                    bench = dict(ew_pct=round(ew * 100, 2), your_pct=round(mine * 100, 2),
                                 excess_vs_ew_pct=round((mine - ew) * 100, 2))
                    # 匿名化时绝不能写 btc_pct：AI 对比收益就能反推出哪个代号是 BTC
                    aliased = bool(getattr(world, 'aliased', False)) or bool((scenario or {}).get('alias'))
                    if not aliased:
                        b = closes.get(getattr(world, 'btc_symbol', None) or 'BTCUSDT')
                        if b and d >= bench_base_day and bench_base_day in b and d in b and float(b[bench_base_day]) > 0:
                            bench['btc_pct'] = round((float(b[d]) / float(b[bench_base_day]) - 1) * 100, 2)
                        elif b and d < bench_base_day:
                            bench['btc_pct'] = 0.0
            except Exception:
                pass
            log.add('MEMORY', dict(
                day=disp_day, date=day_str, equity=round(eq_now, 2), bench=bench,
                positions=pweights, cash_pct=round(100.0 * acct['cash'] / eq_now, 1) if eq_now > 0 else None,
                peak_equity=round(peak, 2),
                drawdown_pct=round(100.0 * (eq_now / peak - 1), 2) if peak > 0 else None,
                history=hist, decisions_recent=recent_dec, fills_recent=recent_fills,
                news_archive=archive,
                note='历史摘要与旧新闻仅供回溯；evidence 引用只能填本轮 evidence 里的 id（旧 id 已过期会被拒）。'))

            # 4) engine.run() -> planner 决策（用 events_since 增量读取，告别 O(N^2)）
            before_seq = log.db.execute('SELECT coalesce(max(seq), 0) FROM log').fetchone()[0]
            state = await engine.run(rounds=16)
            plan = state['plans'][-1] if state['plans'] else None
            new_events = log.events_since(before_seq)
            today_plan = None
            for ev in new_events:
                if ev['kind'] == 'ROUND':
                    dec = ev['data']['decision']
                    decisions_log.append(dict(day=log_day, sim_day=d, date=day_str, seq=ev['seq'],
                                              action=dec.get('action'), reason=dec.get('reason'),
                                              target=dec.get('target'), why_better=dec.get('why_better'),
                                              evidence=dec.get('evidence'), rejudge_if=dec.get('rejudge_if'),
                                              add=dec.get('add'), cancel=dec.get('cancel'),
                                              review_at=dec.get('review_at'), equity=eq_now,
                                              rejected=dec.get('rejected')))
                elif ev['kind'] == 'PLAN':
                    today_plan = ev['data']

            # 5) 新 PLAN 挂单次日收盘成交；若 broker 报错则记 DIAGNOSTIC 且不误清原有合法顺延挂单
            if today_plan and today_plan.get('orders') is not None:
                ord_res = today_plan['orders']
                ord_errs = ord_res.get('errors') or []
                if ord_errs:
                    log.add('DIAGNOSTIC', dict(error='broker_compute_orders_failed', day=log_day, errors=ord_errs))
                else:
                    pending.clear()
                    new_orders = ord_res.get('orders') or []
                    if new_orders:
                        pending.append(dict(due_day=d + 1, plan_day=d, orders=new_orders))

            daily_log.append(dict(day=log_day, sim_day=d, date=day_str, equity=eq_now, cash=round(acct['cash'], 4),
                                  positions=dict(acct['positions']),
                                  sel=(plan or {}).get('selected'), status=(plan or {}).get('status'),
                                  target=(plan or {}).get('target'), orders=(plan or {}).get('orders'),
                                  events=[e for e in events if e.get('day') == d]))
            if log_dir:
                ld = Path(log_dir); ld.mkdir(parents=True, exist_ok=True)
                (ld / 'daily.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in daily_log), encoding='utf-8')
                (ld / 'decisions.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in decisions_log), encoding='utf-8')
                (ld / 'fills.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in fills_log), encoding='utf-8')
                (ld / 'progress.json').write_text(json.dumps(dict(day=d, date=day_str, equity=eq_now)), encoding='utf-8')

        events_all = log.events() if log_dir else None
    finally:
        if world is not None and getattr(world, 'strict_anon', False):
            world.start_day = orig_world_start
        log.close()

    nums = [x['equity'] for x in daily_log] or [float(init_cash)]
    rets = [nums[i + 1] / nums[i] - 1 for i in range(len(nums) - 1) if nums[i] > 0]
    # 有效决策数剔除被引擎拒收的无效轮次，同时保留 rejected_decisions 便于排查
    summary = dict(start_day=start_day, days=days, init_cash=init_cash, final_equity=round(nums[-1], 2),
                   total_pct=round((nums[-1] / init_cash - 1) * 100, 2) if init_cash > 0 else 0.0,
                   sharpe=(round(st.mean(rets) / sd * math.sqrt(ann_periods), 2) if (len(rets) > 2 and (sd := st.stdev(rets)) > 0) else None),
                   fills=len(fills_log),
                   decisions=sum(1 for x in decisions_log if not x.get('rejected')),
                   rejected_decisions=sum(1 for x in decisions_log if x.get('rejected')),
                   log_dir=str(log_dir) if log_dir else None)

    if log_dir:
        ld = Path(log_dir)
        ld.mkdir(parents=True, exist_ok=True)
        (ld / 'ledger.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in events_all), encoding='utf-8')
        (ld / 'daily.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in daily_log), encoding='utf-8')
        (ld / 'fills.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in fills_log), encoding='utf-8')
        (ld / 'decisions.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in decisions_log), encoding='utf-8')
        (ld / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    return dict(daily=daily_log, fills=fills_log, decisions=decisions_log, summary=summary)


if __name__ == '__main__':
    import sys
    from .llm import make_agent
    uni = list(json.loads((ROOT / 'configs/binance-spot-7d.json').read_text(encoding='utf-8'))['universe'])
    closes0 = load_closes(uni)
    scen = {}
    if len(sys.argv) > 2:
        scen = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
    world0, meta, closes0, uni = build_world(closes0, uni, scen)
    agent = make_agent('deepseek-v4.1-flash')
    async def planner(ctx):
        return (await agent.run(json.dumps(ctx, ensure_ascii=False, sort_keys=True))).output
    start = int(datetime(2025, 6, 4, tzinfo=timezone.utc).timestamp()) // 86400
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    ld = ROOT / 'runs' / ('truman_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out = asyncio.run(run_world(closes0, start, days, scenario=scen, world=world0, planner=planner, log_dir=ld))
    (ld / 'interventions.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(out['summary'], ensure_ascii=False))
