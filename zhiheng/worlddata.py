"""楚门的股市的输入层：市场派生指标 + 新闻标题 + 资金费率 + 恐慌贪婪 + 宏观。

全部产出为 Fact 行（dict），subject 必须在 mandate.universe 内（全市场事实挂 'MARKET'）：
  market:  ret1d_pct / ret30d_pct / vol30_pct / dd30_pct / qv24_musd / ram7 / ram30 / eff14 / dd30_z / qv_ratio / cs_rank_ram7
  breadth: breadth_7d_pct / breadth_30d_pct / mkt_median_ret7d_pct / mkt_dispersion_7d_pct（subject='MARKET'）
  funding: funding_3d（非匿名模式且存在 funding.json 时产出，匿名模式下禁止按 BTC/ETH 暴露单币指纹）
  fng:     fng（subject='MARKET'，全市场情绪；宏观/TVL/稳定币/macro_news 同样挂 MARKET）
  news:    news（标题，每条挂在标题提到的币上；未命中成分币的宏观新闻挂 MARKET 用 macro_news）
"""
import json
import math
import os
from pathlib import Path
import re
import statistics as st
import sys
from datetime import datetime, timezone
from hashlib import sha1

from .interventions import AMBIGUOUS_TICKERS

DAY_MS = 86_400_000
ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = (ROOT / 'data') if (ROOT / 'data').exists() else (ROOT.parent / 'data')
_INIT_DATA_DIR = Path(os.environ.get('CHUMEN_DATA', str(_DEFAULT_DATA_DIR)))
DATA_DIR = _INIT_DATA_DIR


def get_data_dir() -> Path:
    """动态解析数据目录：若测试显式改写了模块级 DATA_DIR 则尊重之，否则实时读取 CHUMEN_DATA。"""
    if DATA_DIR != _INIT_DATA_DIR:
        return Path(DATA_DIR)
    env_dir = os.environ.get('CHUMEN_DATA')
    return Path(env_dir) if env_dir else _DEFAULT_DATA_DIR


SYM_NAMES = {
    'BTCUSDT': [r'bitcoin', r'\bBTC\b'], 'ETHUSDT': [r'ethereum', r'\bETH\b'],
    'SOLUSDT': [r'solana'], 'XRPUSDT': [r'\bXRP\b', r'ripple'],
    'BNBUSDT': [r'\bBNB\b'], 'DOGEUSDT': [r'dogecoin', r'\bDOGE\b'],
    'ADAUSDT': [r'cardano'], 'LINKUSDT': [r'chainlink'],
    'AVAXUSDT': [r'avalanche', r'\bAVAX\b'], 'LTCUSDT': [r'litecoin', r'\bLTC\b'],
    'TRXUSDT': [r'\bTRON\b'], 'NEARUSDT': [r'near protocol'],
    'HYPEUSDT': [r'hyperliquid'], 'SUIUSDT': [],
    'ZECUSDT': [r'zcash', r'\bZEC\b'],
}
MACRO_WORDS = re.compile(r'federal reserve|\bfed\b|\bcpi\b|inflation|\betf\b|\bsec\b|regulation|'
                         r'hack|exploit|lawsuit|stablecoin|tariff|interest rate', re.I)


def _hits(title, universe):
    """匹配新闻标题涉及的标的；易碰撞英文常用词仅认全大写或带 $ 前缀，避免误挂。"""
    hits = []
    if not title:
        return hits
    for s in universe:
        base = s[:-4] if s.endswith('USDT') else s
        pats = SYM_NAMES.get(s, [])
        matched = any(re.search(p, title, re.I) for p in pats)
        if not matched:
            if base.upper() in AMBIGUOUS_TICKERS:
                # 仅匹配全大写独立词、带引号/交易对后缀（如 NEARUSDT）或 $ticker（不匹配小写的 near-term / hype / linked）
                matched = bool(
                    re.search(r'(?<![A-Za-z0-9])' + re.escape(base.upper()) + r'(?:USDT|USDC|USD|PERP)?(?![A-Za-z0-9])', title)
                    or re.search(r'(?<![A-Za-z0-9])' + re.escape(base) + r'(?:USDT|USDC|USD|PERP)(?![A-Za-z0-9])', title, re.I)
                    or re.search(r'\$' + re.escape(base) + r'(?:USDT|USDC|USD|PERP)?(?![A-Za-z0-9])', title, re.I)
                )
            else:
                matched = bool(
                    re.search(r'(?<![A-Za-z0-9])' + re.escape(base) + r'(?:USDT|USDC|USD|PERP)?(?![A-Za-z0-9])', title, re.I)
                )
        if matched:
            hits.append(s)
    return hits


def _qvols(universe):
    out = {}
    ddir = get_data_dir()
    for sym in universe:
        p = ddir / 'eval' / f'klines-{sym}.json'
        if not p.exists():
            continue
        out[sym] = {int(r[0]) // DAY_MS: float(r[7]) for r in json.loads(p.read_text(encoding='utf-8'))['rows']}
    return out


def _is_gnews_pt_row(row: dict) -> bool:
    """识别受 Google News 美西自然日截断（07:00/08:00 UTC）影响的历史新闻记录。"""
    if row.get('source') == 'synthetic':
        return False
    if row.get('_feed') == 'gnews':
        return True
    q = str(row.get('query') or '')
    if q.startswith('kw:') or q in ('name', 'macro'):
        return True
    return False


def _shift_date_str(date_str: str, lag_days: int) -> str:
    if lag_days <= 0 or not date_str:
        return date_str
    try:
        dt = datetime.strptime(date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        d_int = int(dt.timestamp()) // 86400 + int(lag_days)
        return datetime.fromtimestamp(d_int * 86400, timezone.utc).strftime('%Y-%m-%d')
    except Exception:
        return date_str


class WorldData:
    def __init__(self, closes, universe, *, news_rows=(), reddit_rows=(), macro=None, chain=None,
                 fng=None, funding=None, qvol=None, aliased=False, btc_symbol='BTCUSDT',
                 macro_lag_days: int = 0, gnews_lag_days: int = 0,
                 strict_anon: bool = False, start_day: int | None = None,
                 periods_per_year: int = 365, vol_floor_pct: float = 10.0):
        # aliased：币名已匿名化（不得向 AI 暴露反推真币基准）；strict_anon：启用虚拟相对日期
        self.aliased, self.btc_symbol = bool(aliased), btc_symbol
        self.strict_anon = bool(strict_anon)
        self.start_day = int(start_day) if start_day is not None else None
        self.periods_per_year = max(1, int(periods_per_year))
        self.vol_floor_pct = max(0.1, float(vol_floor_pct))
        self.macro_lag_days = max(0, int(macro_lag_days))
        self.gnews_lag_days = max(0, int(gnews_lag_days))
        self.closes, self.universe = closes, list(universe)
        self.qvol = qvol if qvol is not None else _qvols(universe)
        self.news = {}
        for r in news_rows:
            title = (r.get('title') or '').strip()
            d_raw = r.get('date')
            if not title or not d_raw:
                continue
            d_eff = _shift_date_str(d_raw, self.gnews_lag_days) if _is_gnews_pt_row(r) else d_raw
            self.news.setdefault(d_eff, []).append(r)
        self.reddit = {}
        for r in reddit_rows:
            title = (r.get('title') or '').strip()
            d_raw = r.get('date')
            if not title or not d_raw:
                continue
            self.reddit.setdefault(d_raw, []).append(r)
        self.macro = macro or {}
        self.chain = chain or {}
        self.fng = fng or {}
        self.funding = funding or {}

    @staticmethod
    def load(universe, news_jsonl=None):
        ddir = get_data_dir()
        news_dir = ddir / 'news'
        if news_jsonl is None and not news_dir.exists():
            print(f'[WorldData] 警告: 未找到新闻目录 {news_dir}（将仅产出量价特征；请检查 CHUMEN_DATA）', file=sys.stderr)
        rows = []
        seen_news: set[tuple[str, str]] = set()

        def _append_news(path: Path, feed_name: str):
            if not path.exists():
                return
            for line in path.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                title = (r.get('title') or '').strip()
                d_str = str(r.get('date') or '')
                if not title or not d_str:
                    continue
                k = (d_str, title.lower())
                if k in seen_news:
                    continue
                seen_news.add(k)
                r['_feed'] = feed_name
                rows.append(r)

        p = Path(news_jsonl) if news_jsonl else news_dir / 'gnews.jsonl'
        _append_news(p, 'gnews')
        for extra in ('gnews_kw.jsonl', 'gnews_2024.jsonl'):
            _append_news(news_dir / extra, 'gnews')
        _append_news(news_dir / 'binance_ann.jsonl', 'binance_ann')

        reddit = []
        seen_reddit: set[tuple[str, str]] = set()
        rp = news_dir / 'reddit.jsonl'
        if rp.exists():
            for line in rp.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                title = (r.get('title') or '').strip()
                d_str = str(r.get('date') or '')
                if not title or not d_str:
                    continue
                k = (d_str, title.lower())
                if k in seen_reddit:
                    continue
                seen_reddit.add(k)
                reddit.append(r)

        macro = {}
        mp = news_dir / 'macro_fred.json'
        if mp.exists():
            macro = json.loads(mp.read_text(encoding='utf-8'))
        chain = {}
        cp = news_dir / 'chain.json'
        if cp.exists():
            chain = json.loads(cp.read_text(encoding='utf-8'))
        fng = {}
        gp = news_dir / 'fng.json'
        if gp.exists():
            for x in json.loads(gp.read_text(encoding='utf-8')).get('data', []):
                d = int(x['timestamp']) // 86400
                fng[d] = (x['value'], x.get('value_classification', ''))
        funding = {}
        fp = news_dir / 'funding.json'
        if fp.exists():
            funding = json.loads(fp.read_text(encoding='utf-8'))
        return dict(news_rows=rows, reddit_rows=reddit, macro=macro, chain=chain, fng=fng, funding=funding)

    def _day_label(self, d: int) -> str:
        if self.strict_anon and self.start_day is not None:
            return f'D{d - self.start_day + 1:03d}'
        return datetime.fromtimestamp(d * 86400, timezone.utc).strftime('%Y-%m-%d')

    def facts(self, d, tick, *, active_universe=None):
        out = []
        uni = list(active_universe) if active_universe is not None else list(self.universe)
        day_real = datetime.fromtimestamp(d * 86400, timezone.utc).strftime('%Y-%m-%d')
        day = self._day_label(d)
        ret7_map, ret30_map, ram7_map = {}, {}, {}
        ret_series_map: dict[str, dict[int, float]] = {}
        sqrt_ann = math.sqrt(self.periods_per_year)
        # 5x24 休市市场（年交易日 < 300）适当放宽特征有效期至 120h，避免跨周末或 3 天长假过期
        feat_exp_h = 120 if self.periods_per_year < 300 else 48
        for sym in uni:
            c = self.closes.get(sym, {})
            if d not in c:
                continue
            px = float(c[d])
            if px <= 0:
                continue

            def add(metric, value, exp_h, ref='sim://klines', subj=sym):
                out.append(dict(id=f'{metric}:{subj}:{day}', subject=subj, metric=metric, value=str(value),
                                source='world', ref=ref, available=tick, expires=tick + exp_h))

            # 按实际有行情的交易日序列滑窗（7x24 下与日历日一致，且天然兼容 5x24 股市/商品休市）
            ks = sorted(k for k in c if k <= d and float(c[k]) > 0)[-35:]
            pxs = [float(c[k]) for k in ks]
            if len(pxs) >= 2 and pxs[-2] > 0:
                add('ret1d_pct', round((px / pxs[-2] - 1) * 100, 2), feat_exp_h)
            ret7_pct = None
            if len(pxs) >= 8 and pxs[-8] > 0:
                ret7_pct = (px / pxs[-8] - 1) * 100
                ret7_map[sym] = ret7_pct
            ret30_pct = None
            if len(pxs) >= 31 and pxs[-31] > 0:
                ret30_pct = (px / pxs[-31] - 1) * 100
                ret30_map[sym] = ret30_pct
                add('ret30d_pct', round(ret30_pct, 2), feat_exp_h)
            # vol30_pct 与 dd30_pct 基于最近 30 个交易日收益/价格计算，并按日期键留存供相关性精准对齐
            vol30_pct = None
            day_rets = {
                ks[i]: pxs[i] / pxs[i - 1] - 1
                for i in range(max(1, len(pxs) - 30), len(pxs))
                if pxs[i - 1] > 0
            }
            rets = list(day_rets.values())
            if len(rets) >= 20:
                ret_series_map[sym] = day_rets
                vol30_pct = round(st.pstdev(rets) * 100 * sqrt_ann, 1)
                add('vol30_pct', vol30_pct, feat_exp_h)
            dd30_pct = None
            win_px = pxs[-30:]
            if len(win_px) >= 2:
                hi = max(win_px)
                if hi > 0:
                    dd30_pct = round((px / hi - 1) * 100, 2)
                    add('dd30_pct', dd30_pct, feat_exp_h)
            # 市场无关的标准化量价特征：使用 Profile 贯通的 vol_floor_pct，避免低波资产被硬编码 10% 钝化
            if vol30_pct is not None:
                denom_vol = max(vol30_pct, self.vol_floor_pct)
                if ret7_pct is not None:
                    r7 = round(ret7_pct / denom_vol, 3)
                    ram7_map[sym] = r7
                    add('ram7', r7, feat_exp_h)
                if ret30_pct is not None:
                    add('ram30', round(ret30_pct / denom_vol, 3), feat_exp_h)
                if dd30_pct is not None:
                    daily_vol = max(vol30_pct / sqrt_ann, self.vol_floor_pct / sqrt_ann)
                    add('dd30_z', round(dd30_pct / daily_vol, 2), feat_exp_h)
            if len(pxs) >= 15:
                lpx = [math.log(x) for x in pxs[-15:]]
                net = lpx[-1] - lpx[0]
                path = sum(abs(lpx[i] - lpx[i - 1]) for i in range(1, 15))
                add('eff14', round(net / path, 3) if path > 0 else 0.0, feat_exp_h)
            qs = self.qvol.get(sym, {})
            q = qs.get(d)
            if q is not None:
                # 即使成交额为 0.0 也必须显式产出，避免死币因缺失 qv24_musd 绕过流动性过滤
                add('qv24_musd', round(float(q) / 1e6, 1), feat_exp_h)
            q_ks = [k for k in ks if k in qs and float(qs[k]) > 0]
            q30 = [float(qs[k]) for k in q_ks[-30:]]
            # 分子按最近 7 个交易日统计（零/缺成交计 0.0），防止死币连续零成交却仍报 qv_ratio≈1.0
            q7_win = [max(0.0, float(qs.get(k, 0.0) or 0.0)) for k in ks[-7:]]
            if len(q30) >= 20 and len(q7_win) >= 5:
                avg30 = sum(q30) / len(q30)
                if avg30 > 0:
                    add('qv_ratio', round((sum(q7_win) / len(q7_win)) / avg30, 2), feat_exp_h)
            # 仅非匿名模式下输出单币资金费率（匿名模式下全池仅 BTC/ETH 有 funding 会暴露身份）
            if not self.aliased and sym in self.funding:
                end_ms = (d + 1) * DAY_MS - 1
                lo_ms = end_ms - 3 * DAY_MS
                rates = [float(r[1]) for r in self.funding[sym] if lo_ms < int(r[0]) <= end_ms]
                if rates:
                    add('funding_3d', round(sum(rates) / len(rates) * 100, 4), feat_exp_h, ref='binance://funding')
        # 横截面风险调整动量排名（严格限定在当前可交易池 uni 内）
        if ram7_map:
            ranked_ram = sorted(ram7_map.items(), key=lambda kv: (-kv[1], kv[0]))
            n_ram = len(ranked_ram)
            for idx, (sym, _) in enumerate(ranked_ram, 1):
                out.append(dict(id=f'cs_rank_ram7:{sym}:{day}', subject=sym, metric='cs_rank_ram7',
                                value=f'{idx}/{n_ram}', source='world', ref='sim://klines',
                                available=tick, expires=tick + feat_exp_h))
        # 全市场广度与横截面体制特征（供总仓位与市场状态判断）
        if ret7_map:
            r7_vals = list(ret7_map.values())
            breadth7 = round(100.0 * sum(1 for v in r7_vals if v > 0) / len(r7_vals), 1)
            out.append(dict(id=f'breadth_7d_pct:{day}', subject='MARKET', metric='breadth_7d_pct',
                            value=str(breadth7), source='world', ref='sim://klines',
                            available=tick, expires=tick + feat_exp_h))
            out.append(dict(id=f'mkt_median_ret7d_pct:{day}', subject='MARKET', metric='mkt_median_ret7d_pct',
                            value=str(round(st.median(r7_vals), 2)), source='world', ref='sim://klines',
                            available=tick, expires=tick + feat_exp_h))
            if len(r7_vals) >= 2:
                out.append(dict(id=f'mkt_dispersion_7d_pct:{day}', subject='MARKET', metric='mkt_dispersion_7d_pct',
                                value=str(round(st.stdev(r7_vals), 2)), source='world', ref='sim://klines',
                                available=tick, expires=tick + feat_exp_h))
        if ret30_map:
            r30_vals = list(ret30_map.values())
            breadth30 = round(100.0 * sum(1 for v in r30_vals if v > 0) / len(r30_vals), 1)
            out.append(dict(id=f'breadth_30d_pct:{day}', subject='MARKET', metric='breadth_30d_pct',
                            value=str(breadth30), source='world', ref='sim://klines',
                            available=tick, expires=tick + feat_exp_h))
        # 全市场 30 日样本平均相关性（严格按公共交易日交集对齐，防局部停牌导致日期错位相关性暴跌）
        corr_syms = sorted(ret_series_map)
        if len(corr_syms) >= 2:
            corrs = []
            for i_c in range(len(corr_syms)):
                di = ret_series_map[corr_syms[i_c]]
                for j_c in range(i_c + 1, len(corr_syms)):
                    dj = ret_series_map[corr_syms[j_c]]
                    common = sorted(set(di) & set(dj))[-30:]
                    if len(common) < 15:
                        continue
                    a_c = [di[k] for k in common]
                    b_c = [dj[k] for k in common]
                    ma, mb = st.mean(a_c), st.mean(b_c)
                    num = sum((u - ma) * (v - mb) for u, v in zip(a_c, b_c))
                    da = math.sqrt(sum((u - ma) ** 2 for u in a_c))
                    db = math.sqrt(sum((v - mb) ** 2 for v in b_c))
                    if da > 1e-12 and db > 1e-12:
                        corrs.append(max(-0.5, min(0.99, num / (da * db))))
            if corrs:
                avg_c = round(max(0.0, min(0.95, st.mean(corrs))), 3)
                out.append(dict(id=f'mkt_avg_corr_30d:{day}', subject='MARKET', metric='mkt_avg_corr_30d',
                                value=str(avg_c), source='world', ref='sim://klines',
                                available=tick, expires=tick + feat_exp_h))
        # 宏观（FRED 日度，从 macro_lag_days 起往前找最近一个可用交易日，防发布滞后前视）
        for k, series in self.macro.items():
            for back in range(self.macro_lag_days, self.macro_lag_days + 6):
                ks = str(d - back)
                v = series[ks] if ks in series else series.get(d - back)   # 不能用 or：值为 0 时会被误判为缺失
                if v is not None:
                    out.append(dict(id=f'macro_{k}:{day}', subject='MARKET', metric=f'macro_{k}',
                                    value=str(round(float(v), 2)), source='world', ref=f'FRED:{k}',
                                    available=tick, expires=tick + 72))
                    break
        # 链上：TVL / 稳定币总市值（十亿美元）
        for k, label in (('tvl', 'tvl_busd'), ('stablecoin', 'stablecoin_busd')):
            series = self.chain.get(k) or {}
            for back in range(0, 6):
                ks = str(d - back)
                v = series[ks] if ks in series else series.get(d - back)   # 不能用 or：值为 0 时会被误判为缺失
                if v is not None:
                    out.append(dict(id=f'{label}:{day}', subject='MARKET', metric=label,
                                    value=str(round(float(v) / 1e9, 2)), source='world', ref=f'defillama:{k}',
                                    available=tick, expires=tick + 72))
                    break
        # 恐慌贪婪（支持最多回溯 3 天前向填充防单日接口缺口）
        for back in range(0, 4):
            if (d - back) in self.fng:
                v, cls = self.fng[d - back]
                out.append(dict(id=f'fng:{day}', subject='MARKET', metric='fng', value=f'{v} ({cls})',
                                source='world', ref='alternative.me/fng', available=tick, expires=tick + 72))
                break
        # 新闻（当天可见的，按 fact id 去重防同标题多链接碰撞）
        emitted_ids: set[str] = set()
        for r in self.news.get(day_real, []):
            title = (r.get('title') or '').strip()[:900]
            if not title:
                continue
            h = sha1(title.encode()).hexdigest()[:8]
            ref = (r.get('link') or r.get('url') or 'news')[:1000]
            hits = _hits(title, uni)
            for s in hits:
                fid = f'news:{s}:{day}:{h}'
                if fid in emitted_ids:
                    continue
                emitted_ids.add(fid)
                out.append(dict(id=fid, subject=s, metric='news', value=title,
                                source='world', ref=ref, available=tick, expires=tick + 72))
            # 凡命中宏观关键词的新闻（无论是否同时提及池内标的）均同步挂 MARKET，消除宏观工单覆盖盲区
            if MACRO_WORDS.search(title):
                fid = f'macro:{day}:{h}'
                if fid in emitted_ids:
                    continue
                emitted_ids.add(fid)
                out.append(dict(id=fid, subject='MARKET', metric='macro_news', value=title,
                                source='world', ref=ref, available=tick, expires=tick + 72))
        # Reddit 帖子（按分数取前 40 条/天，挂提到的币；没提到任何币的不要）
        rr = sorted(self.reddit.get(day_real, []), key=lambda x: -int(x.get('score') or 0))[:40]
        for r in rr:
            title = (r.get('title') or '').strip()[:400]
            if not title:
                continue
            h = sha1(title.encode()).hexdigest()[:8]
            hits = _hits(title, uni)
            val = f"{title} [r/{r.get('sub')} score={r.get('score')} comments={r.get('num_comments')}]"
            ref = (r.get('link') or r.get('url') or 'reddit')[:1000]
            for s in hits:
                fid = f'reddit:{s}:{day}:{h}'
                if fid in emitted_ids:
                    continue
                emitted_ids.add(fid)
                out.append(dict(id=fid, subject=s, metric='reddit', value=val[:900],
                                source='world', ref=ref, available=tick, expires=tick + 72))
        return out
