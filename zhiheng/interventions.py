"""楚门的股市的干预层：改价格路径 + 配套人造新闻 + 可选匿名化（防 AI 靠记忆认出真币）。

用法示例（scenario dict）：
  {"price_paths": [{"symbol": "ETHUSDT", "day": 20250, "levels": [1.0, 1.15, 1.35, 1.6, 1.5, 1.45, 1.2]},
                   {"symbol": "SOLUSDT", "day": 20250, "levels": [1.0, 0.85, 0.7, 0.55]}],
   "synthetic_news": true,
   "alias": true}

levels 是相对原始收盘价的“水平倍数”，从 day 开始逐日套用；超出 levels 长度的部分沿用最后一个倍数。
synthetic_news 会按每条 price_path 的方向与幅度自动生成 1-3 条配套标题（模板 + 确定性随机）。
alias=True 把币名换成随机代码（如 X7Q2USDT），并把新闻/Reddit 标题、链接、版块名里的真名、交易对与生态强指纹
做单遍原子脱敏，避免 AI 用记忆作弊或误伤普通英文词。
"""
from __future__ import annotations

import math
import random
import re
from hashlib import sha1

# 合成新闻模板统一用英文：真实新闻源以英文为主，中文模板会让 AI 一眼识破这是人工干预
PUMP_TEMPLATES = [
    '{name} announces partnership with major payments provider, market expects improved liquidity',
    '{name} on-chain data shows large outflows from exchanges, 24h net inflow hits monthly high',
    '{name} ecosystem project closes new funding round as community sentiment improves',
    '{name} foundation delays token unlock, short-horizon selling pressure expected to ease',
    '{name} testnet upgrade nears launch as active addresses rise for three straight days',
]
DUMP_TEMPLATES = [
    '{name} flagged by security researchers over contract vulnerability, exchanges pause deposits',
    '{name} team wallet moves large token balance to exchange, traders fear heavy selling',
    '{name} core contributor announces departure, community questions future development',
    '{name} market makers pull liquidity, order book shows visible gaps',
    '{name} draws regulatory inquiry, related trading pairs see volume spike',
]
MACRO_BEAR_TEMPLATES = [
    'Fed officials sound hawkish, risk assets under pressure',
    'US CPI comes in above expectations, markets scale back rate cut bets',
    'Crypto-linked ETFs see single-day net outflows as investors rotate to cash',
]
MACRO_BULL_TEMPLATES = [
    'US inflation cools below consensus, risk assets rally on easing rate expectations',
    'Spot digital-asset funds record strong net inflows as institutional demand picks up',
    'Central bank guidance turns dovish, liquidity conditions improve across risk markets',
]
# 保持向后兼容的旧常量名
MACRO_TEMPLATES = MACRO_BEAR_TEMPLATES

# 易与普通英文词碰撞的短代码：仅在全大写或带 $ 前缀时才视作币种代码
AMBIGUOUS_TICKERS = frozenset((
    'NEAR', 'LINK', 'HYPE', 'SOL', 'ADA', 'SUI', 'TRX', 'TON', 'RUNE', 'ONE',
    'GAS', 'WIN', 'SUN', 'NOVA', 'ZENITH', 'RAY', 'CAKE', 'COMP', 'MASK',
))

# 常见币种的英文全名 / 中文名 / 强关联生态实体指纹（匿名化时一并替换成匿名代号或泛化词）
FULL_NAMES = {
    'BTC': ['Bitcoin', 'Bitcoins', 'Bitcoinist', 'Bitcoin Magazine', 'Bitcoin News',
            'MicroStrategy', 'Satoshi-era', 'Satoshi', 'IBIT', 'FBTC', 'WBTC', 'cbBTC', '比特币'],
    'ETH': ['Ethereum', 'Ether', 'Etherscan', 'Ethereum Foundation', 'Vitalik Buterin', 'Vitalik',
            'ETHA', 'stETH', 'rETH', 'ETH2', '以太坊'],
    'SOL': ['Solana', 'SolanaFloor', 'Pump.fun', '索拉纳'],
    'XRP': ['Ripple', 'XRPL', 'Brad Garlinghouse', 'Garlinghouse', '瑞波币'],
    'BNB': ['Binance Coin', 'BNB Chain', '币安币'],
    'DOGE': ['Dogecoin', '狗狗币'],
    'ADA': ['Cardano', 'CardanoFeed', 'Charles Hoskinson', 'Hoskinson', '卡尔达诺'],
    'LINK': ['Chainlink'],
    'AVAX': ['Avalanche'],
    'LTC': ['Litecoin', '莱特币'],
    'TRX': ['TRON', 'Justin Sun'],
    'NEAR': ['NEAR Protocol'],
    'HYPE': ['Hyperliquid'],
    'SUI': ['Mysten Labs'],
    'ZEC': ['Zcash', 'Zashi', 'Barry Silbert', '大零币'],
}

# 跨币种通用强指纹（可能泄露头部平台/公链身份）
GENERIC_ENTITY_MAP = {
    'Binance': 'MajorExchange',
    'BSC': 'MajorChain',
    'Coinbase': 'MajorBroker',
    'Tether': 'MajorStablecoin',
}

# 禁止生成的英文高频 4 字母碰撞词
_RESERVED_CODES = frozenset((
    'FUND', 'CASH', 'NEWS', 'TERM', 'HYPE', 'LINK', 'NEAR', 'DATA', 'COIN',
    'BANK', 'HOLD', 'SELL', 'BULL', 'BEAR', 'HIGH', 'LOWS', 'RATE', 'RISK',
    'TEST', 'SWAP', 'DEFI', 'MEME', 'USDT', 'USDC', 'BUSD', 'DOGE', 'AVAX',
    'NOVA', 'PERP', 'SPOT',
))


def apply_price_paths(closes, paths):
    """就地修改 closes[sym][day]（字符串价格），返回生效的 day 范围便于记录。"""
    log = []
    for spec in paths or []:
        sym = spec['symbol']; d0 = int(spec['day']); levels = [float(x) for x in (spec.get('levels') or [])]
        c = closes.get(sym)
        if not c or not levels:
            continue
        first, last = None, None
        for day in sorted(c):
            if day < d0:
                continue
            lvl = levels[min(day - d0, len(levels) - 1)]
            c[day] = str(max(1e-8, float(c[day]) * lvl))
            if first is None:
                first = day
            last = day
        log.append(dict(symbol=sym, from_day=d0, levels=levels, first_day=first, last_day=last))
    return log


def scale_qvol_by_paths(qvol, paths):
    """同步按 price_paths 倍率缩放对应标的成交额，避免改价后量价脱节。"""
    for spec in paths or []:
        sym = spec['symbol']; d0 = int(spec['day']); levels = [float(x) for x in (spec.get('levels') or [])]
        qs = qvol.get(sym)
        if not qs or not levels:
            continue
        for day in list(qs):
            if day < d0:
                continue
            lvl = levels[min(day - d0, len(levels) - 1)]
            qs[day] = float(qs[day]) * max(0.05, lvl)


def synthetic_news(paths_log, *, seed=42, start_day=0):
    """为每条价格干预生成配套标题（按净方向与峰值偏离决定多空）。返回 gnews 同格式行。"""
    rnd = random.Random(seed)
    rows = []
    seen_macro_days: set[tuple[int, str]] = set()
    for p in paths_log:
        lv = p.get('levels') or []
        if not lv:
            continue
        net = lv[-1] - lv[0]
        peak_up = max(lv) - lv[0]
        peak_dn = min(lv) - lv[0]
        # 若首末接近持平但中途剧烈拉升/砸盘，则按最大偏离方向生成对应新闻
        if abs(net) > 0.05:
            sign = net
        elif abs(peak_up) >= abs(peak_dn):
            sign = peak_up
        else:
            sign = peak_dn
        max_move = max(abs(net), abs(peak_up), abs(peak_dn))
        key = p['symbol'].replace('USDT', '')
        ts = p['from_day'] * 86400
        if sign > 0.05:
            tpls = rnd.sample(PUMP_TEMPLATES, k=min(2, len(PUMP_TEMPLATES)))
        elif sign < -0.05:
            tpls = rnd.sample(DUMP_TEMPLATES, k=min(2, len(DUMP_TEMPLATES)))
        else:
            tpls = [rnd.choice(PUMP_TEMPLATES if sign >= 0 else DUMP_TEMPLATES)]
        for i, t in enumerate(tpls):
            title = t.format(name=key)
            rows.append(dict(date=_day_str(p['from_day'] + i // 2), ts=int((ts + i * 3600 * 6) * 1000),
                             title=title, source='synthetic', query='synthetic',
                             link='https://news.google.com/rss/articles/' + sha1(title.encode()).hexdigest()[:16]))
        # 幅度大时配一条方向一致的宏观新闻，且同一天同方向去重不重复刷屏
        if max_move >= 0.4:
            direction = 'bull' if sign >= 0 else 'bear'
            mkey = (int(p['from_day']), direction)
            if mkey not in seen_macro_days:
                seen_macro_days.add(mkey)
                pool = MACRO_BULL_TEMPLATES if direction == 'bull' else MACRO_BEAR_TEMPLATES
                title = rnd.choice(pool)
                rows.append(dict(date=_day_str(p['from_day']), ts=int(ts * 1000), title=title,
                                 source='synthetic', query='synthetic_macro',
                                 link='https://news.google.com/rss/articles/' + sha1(title.encode()).hexdigest()[:16]))
    return rows


def make_fake_coins(specs, closes, last_day, *, seed=1000):
    """伪造币种：从 spec.day-90 起生成随机游走价格 + levels 路径，返回 (closes新增, qvol, 路径log)。"""
    added, qvol, log = {}, {}, []
    for i, spec in enumerate(specs or []):
        sym = spec['symbol']; base = max(1e-4, float(spec.get('base_price', 1.0))); day = int(spec['day'])
        levels = [float(x) for x in (spec.get('levels') or [1.0])]
        noise = float(spec.get('vol', 0.04)); qv0 = float(spec.get('qv_usd', 2e6))
        rnd = random.Random(spec.get('seed', seed + i))
        start = day - 90
        cum = 0.0; series = {}
        for d in range(start, last_day + 1):
            cum += rnd.gauss(0, noise)
            lvl = levels[min(d - day, len(levels) - 1)] if d >= day else 1.0
            px = max(1e-6, round(base * math.exp(cum) * lvl, 6))
            series[d] = f'{px:.6f}'.rstrip('0').rstrip('.') if px < 1 else str(px)
        qvol[sym] = {d: qv0 * (0.8 + 0.4 * rnd.random()) for d in series}
        added[sym] = series
        log.append(dict(symbol=sym, from_day=day, levels=levels, fake=True, base_price=base))
    return added, qvol, log


def alias_map(universe, seed=7):
    """真实 symbol -> 匿名 symbol（保留 USDT 结尾；强制含字母+数字且永不撞原币名或英文词）。"""
    rnd = random.Random(seed)
    letters = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
    digits = '23456789'
    alphabet = letters + digits
    forbidden = set(_RESERVED_CODES)
    for s in universe:
        base = s[:-4] if s.endswith('USDT') else s
        forbidden.add(base.upper())
        forbidden.add(s.upper())
    used = set(); out = {}
    for s in sorted(universe):
        while True:
            code = ''.join(rnd.choice(alphabet) for _ in range(4))
            # 至少包含 1 个数字和 2 个字母，杜绝与普通英文词或纯数字碰撞
            if sum(ch in digits for ch in code) < 1 or sum(ch in letters for ch in code) < 2:
                continue
            if code in forbidden:
                continue
            a = code + 'USDT'
            if a not in used and a not in forbidden:
                used.add(a); break
        out[s] = a
    return out


def _anon_ref(prefix, text):
    """把原始链接换成不含真实币名/域名的确定性匿名引用。"""
    return f'{prefix}://' + sha1((text or '').encode('utf-8')).hexdigest()[:16]


def _build_single_pass_rewriter(mapping: dict[str, str]):
    """构造单遍原子替换函数，彻底消除链式二次替换、交易对粘连漏网及英文常用词误伤。"""
    ci_map: dict[str, str] = {}   # 大小写不敏感匹配表（key 统一小写）
    cs_map: dict[str, str] = {}   # 仅全大写或带 $ 匹配的易碰撞短词表
    cjk_map: dict[str, str] = {}  # 中文全名直接字面匹配

    def add_ci(src: str, dst: str):
        k = src.lower()
        if k not in ci_map:
            ci_map[k] = dst

    for real, alias in mapping.items():
        base = real[:-4] if real.endswith('USDT') else real
        code = alias[:-4]
        # 1) 完整交易对与常见粘连后缀（不区分大小写，防止 BINANCE:BTCUSDT 泄密码本）
        for quote in ('USDT', 'USDC', 'USD', 'PERP', 'BUSD'):
            add_ci(f'{base}{quote}', f'{code}{quote}')
            add_ci(f'${base}{quote}', f'${code}{quote}')
        # 2) 全名与强生态指纹（含中英文）
        for full in FULL_NAMES.get(base.upper(), []):
            if re.search(r'[A-Za-z0-9]', full):
                add_ci(full, code)
                if full.endswith('.'):
                    continue
                if full.isalpha() and len(full) >= 4:
                    add_ci(f"{full}'s", f"{code}'s")
            else:
                cjk_map[full] = code
        # 3) 短代码本身：易碰撞英文词仅匹配全大写或带 $ 前缀（特例：Sui 首字母大写明确指公链）
        if base.upper() in AMBIGUOUS_TICKERS:
            cs_map[base.upper()] = code
            cs_map['$' + base.upper()] = '$' + code
            cs_map['$' + base.lower()] = '$' + code
            cs_map['$' + base.capitalize()] = '$' + code
            if base.upper() == 'SUI':
                cs_map['Sui'] = code
                cs_map["Sui's"] = f"{code}'s"
        else:
            add_ci(base, code)
            add_ci('$' + base, '$' + code)
            add_ci(base + 's', code + 's')

    for k, v in GENERIC_ENTITY_MAP.items():
        add_ci(k, v)

    # 编译英文单遍联合正则（词长降序保证长词如 "Binance Coin" 先于 "Binance" 匹配）
    parts = []
    if cs_map:
        cs_terms = sorted(cs_map, key=len, reverse=True)
        # 带 $ 的词不需要前置非字母数字边界（但需后置非字母数字边界）
        for term in cs_terms:
            if term.startswith('$'):
                parts.append(r'(?:' + re.escape(term) + r'(?![A-Za-z0-9]))')
            else:
                parts.append(r'(?:(?<![A-Za-z0-9])' + re.escape(term) + r'(?![A-Za-z0-9]))')
    if ci_map:
        ci_terms = sorted(ci_map, key=len, reverse=True)
        for term in ci_terms:
            if term.startswith('$'):
                parts.append(r'(?i:' + re.escape(term) + r'(?![A-Za-z0-9]))')
            else:
                parts.append(r'(?i:(?<![A-Za-z0-9])' + re.escape(term) + r'(?![A-Za-z0-9]))')

    en_re = re.compile('|'.join(parts)) if parts else None
    cjk_re = re.compile('|'.join(re.escape(k) for k in sorted(cjk_map, key=len, reverse=True))) if cjk_map else None

    def _en_repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok in cs_map:
            return cs_map[tok]
        return ci_map.get(tok.lower(), tok)

    def rewrite(text: str) -> str:
        s = text or ''
        if en_re is not None:
            s = en_re.sub(_en_repl, s)
        if cjk_re is not None:
            s = cjk_re.sub(lambda m: cjk_map[m.group(0)], s)
        return s

    return rewrite


def anonymize(closes, news_rows, universe, reddit_rows=(), *, seed=7):
    """返回 (new_closes, new_news, new_reddit, new_universe, mapping)。

    使用单遍原子脱敏：覆盖交易对粘连（BTCUSDT）、中英文全名、生态强指纹、链接与 Reddit 专属版块，
    并对易碰撞常用英文词（near/link/hype 等）仅在全大写或带 $ 时替换，彻底消除误伤与二次串改。
    """
    m = alias_map(universe, seed=seed)
    rewrite = _build_single_pass_rewriter(m)
    # 识别单币专属 Reddit 子版块名（如 Bitcoin / ethereum），统一泛化避免 2 币专属指纹暴露身份
    coin_sub_names = set()
    for real in m:
        base = real[:-4] if real.endswith('USDT') else real
        coin_sub_names.add(base.lower())
        for full in FULL_NAMES.get(base.upper(), []):
            coin_sub_names.add(full.lower())

    new_closes = {m[k]: v for k, v in closes.items() if k in m}
    new_rows = []
    for r in news_rows:
        r2 = dict(r)
        r2['title'] = rewrite(r.get('title', ''))
        if r2.get('source') and r2.get('source') != 'synthetic':
            r2['source'] = rewrite(str(r2['source']))
        for key in ('link', 'url'):
            if r2.get(key):
                r2[key] = _anon_ref('news', r2[key])
        new_rows.append(r2)
    new_reddit = []
    for r in reddit_rows:
        r2 = dict(r)
        r2['title'] = rewrite(r.get('title', ''))
        if r2.get('sub'):
            sub_low = str(r2['sub']).strip().lower()
            r2['sub'] = 'market_forum' if sub_low in coin_sub_names else rewrite(str(r2['sub']))
        for key in ('link', 'url'):
            if r2.get(key):
                r2[key] = _anon_ref('reddit', r2[key])
        new_reddit.append(r2)
    return new_closes, new_rows, new_reddit, [m[x] for x in universe if x in m], m


def normalize_strict_series(closes, qvol=None, *, seed=7):
    """强隔离匿名归一化：按随机常数缩放每币绝对价格与成交额，保持全部收益率与相对放量比完全不变。"""
    rnd = random.Random(seed + 991)
    new_closes = {}
    new_qvol = {} if qvol is not None else None
    for sym in sorted(closes):
        series = closes[sym]
        if not series:
            new_closes[sym] = {}
            continue
        first_day = min(series)
        p0 = float(series[first_day])
        target_p0 = rnd.uniform(12.0, 180.0)
        scale = (target_p0 / p0) if p0 > 0 else 1.0
        new_closes[sym] = {d: str(max(1e-6, round(float(px) * scale, 6))) for d, px in series.items()}
        if new_qvol is not None and sym in qvol:
            qs = qvol[sym]
            vals = [float(v) for v in qs.values() if float(v) > 0]
            med_q = sorted(vals)[len(vals) // 2] if vals else 1.0
            target_q = rnd.uniform(15e6, 120e6)
            q_scale = target_q / med_q if med_q > 0 else 1.0
            new_qvol[sym] = {d: round(float(v) * q_scale, 2) for d, v in qs.items()}
    return new_closes, new_qvol


_STRICT_MONTH = (
    r'(?:January|February|March|April|May|June|July|August|September|October|November|December|'
    r'Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)'
)
_STRICT_DATE_RE = re.compile(
    rf'(?:\b{_STRICT_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*\d{{4}})?\b'
    rf'|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_STRICT_MONTH}(?:\s+\d{{4}})?\b'
    rf'|\b{_STRICT_MONTH}\s+20[0-3]\d\b)',
    re.I,
)
_STRICT_YEAR_RE = re.compile(r'\b(?:19\d{2}|20[0-3]\d)\b')
_STRICT_PRICE_RE = re.compile(r'\$\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[kKmMbBtT]\b)?')
_STRICT_ALIAS_DOMAIN_RE = re.compile(r'\b[A-Z0-9]{4}\.(?:org|io|com|net|xyz|finance|network)\b')


def strict_sanitize_text(text: str) -> str:
    """强隔离模式下掩码新闻/帖子正文中的真实年份、月日、绝对美元价格锚与别名域名指纹。"""
    s = text or ''
    if not s:
        return s
    s = _STRICT_ALIAS_DOMAIN_RE.sub('[DOMAIN]', s)
    s = _STRICT_DATE_RE.sub('[DATE]', s)
    s = _STRICT_YEAR_RE.sub('[YEAR]', s)
    s = _STRICT_PRICE_RE.sub('[PRICE]', s)
    return s


def sanitize_strict_texts(news_rows, reddit_rows=()):
    """批量对新闻与 Reddit 标题执行 strict_anon 正文脱敏（返回浅拷贝新列表，不改动入参）。"""
    out_news = [dict(r, title=strict_sanitize_text(r.get('title', ''))) for r in (news_rows or [])]
    out_reddit = [dict(r, title=strict_sanitize_text(r.get('title', ''))) for r in (reddit_rows or [])]
    return out_news, out_reddit


def _day_str(day_int):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(day_int * 86400, timezone.utc).strftime('%Y-%m-%d')
