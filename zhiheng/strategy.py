"""资产无关的通用投研策略底座与 AI 叠加层（Quant-Core + LLM-Overlay）。

四个正交、可独立开关消融的模块：
1. anchored_weights：有界锚定配重（等权 / 有界逆波锚点 + 带上下界单纯形投影，消除蚂蚁仓与单边赌注）
2. should_hold_no_trade：无交易死区（拦截微小漂移碎单，放行新增建仓与排雷清仓）
3. QuantCoreStrategy：纯量化多体制底座（现金为唯一防御工具、风险调整动量 + 路径效率选币、持仓缓冲）
4. StrategyOverlay：包装任意 AI planner，注入量化参考提案与 Thesis Ledger，并施加可选配重约束与死区纪律
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import statistics as st
from typing import Any

from .contracts import Decision, Target


@dataclass(frozen=True)
class MarketProfile:
    """显式市场配置档位：将年化天数、波动率尺度、目标波动与分化阈值与具体资产类解耦。"""
    name: str
    periods_per_year: int = 365
    short_window: int = 7
    target_vol_pct: float | None = 65.0
    vol_floor_pct: float = 10.0
    inv_vol_floor_pct: float = 20.0
    default_vol_pct: float = 60.0
    dispersion_threshold_pct: float = 12.0
    min_qv_musd: float = 0.5


MARKET_PROFILES: dict[str, MarketProfile] = {
    'crypto_24x7': MarketProfile(
        name='crypto_24x7', periods_per_year=365, short_window=7,
        target_vol_pct=65.0, vol_floor_pct=10.0, inv_vol_floor_pct=20.0,
        default_vol_pct=60.0, dispersion_threshold_pct=12.0, min_qv_musd=0.5,
    ),
    'equity_5x24': MarketProfile(
        name='equity_5x24', periods_per_year=252, short_window=7,
        target_vol_pct=20.0, vol_floor_pct=5.0, inv_vol_floor_pct=8.0,
        default_vol_pct=20.0, dispersion_threshold_pct=4.0, min_qv_musd=0.5,
    ),
}


def resolve_profile(profile: str | MarketProfile | None) -> MarketProfile:
    if isinstance(profile, MarketProfile):
        return profile
    key = profile or 'crypto_24x7'
    if key not in MARKET_PROFILES:
        raise ValueError(f'unknown market profile: {key!r} (available: {sorted(MARKET_PROFILES)})')
    return MARKET_PROFILES[key]


def _calc_z7d(
    f: dict[str, float],
    *,
    periods_per_year: int = 365,
    short_window: int = 7,
    vol_floor_pct: float = 10.0,
) -> float | None:
    """计算无量纲短周期风险调整动量 z-score（尺度不变：兼容任意波动率与交易日历资产）。"""
    scale = math.sqrt(float(periods_per_year) / float(max(1, short_window)))
    if 'ram7' in f:
        return float(f['ram7']) * scale
    if 'ret7d_closed' in f and 'vol30_pct' in f and float(f['vol30_pct']) > 0:
        denom = max(float(f['vol30_pct']), float(vol_floor_pct))
        return (float(f['ret7d_closed']) * 100.0 / denom) * scale
    return None


def _project_bounded_simplex(raw: list[float], low: list[float], high: list[float], total: float) -> list[float]:
    """将目标向量 raw 投影到带上下界的单纯形 {w: low_i <= w_i <= high_i, sum(w) == total}。

    通过二分寻找拉格朗日乘子 tau，满足 sum(clip(raw_i - tau, low_i, high_i)) == total，
    保证全局 L2 最优投影、严格守恒总权重且永不越界。
    """
    n = len(raw)
    if n == 0:
        return []
    sum_l, sum_h = sum(low), sum(high)
    if total <= sum_l + 1e-12:
        return list(low)
    if total >= sum_h - 1e-12:
        return list(high)

    # 寻找使 f(tau) = sum(clip(raw_i - tau, low_i, high_i)) == total 的唯一 tau（f 单调不增）
    lo_tau = min(r - h for r, h in zip(raw, high)) - 1.0
    hi_tau = max(r - l for r, l in zip(raw, low)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo_tau + hi_tau)
        val = sum(min(h, max(l, r - mid)) for r, l, h in zip(raw, low, high))
        if val > total:
            lo_tau = mid
        else:
            hi_tau = mid
    tau = 0.5 * (lo_tau + hi_tau)
    out = [min(h, max(l, r - tau)) for r, l, h in zip(raw, low, high)]
    # 消除浮点尾差，将极小误差吸收到未贴边的分量上
    err = total - sum(out)
    if abs(err) > 1e-12:
        for i in range(n):
            cand = out[i] + err
            if low[i] - 1e-12 <= cand <= high[i] + 1e-12:
                out[i] = min(high[i], max(low[i], cand))
                break
    return out


def anchored_weights(
    symbols: list[str],
    total_weight: float,
    raw_weights: dict[str, float] | None = None,
    *,
    method: str = 'equal',
    vols: dict[str, float] | None = None,
    band: float = 0.35,
    max_vol_ratio: float = 2.5,
    max_single_weight: float = 1.0,
    inv_vol_floor_pct: float = 20.0,
    default_vol_pct: float = 60.0,
) -> dict[str, float]:
    """计算入选标的的有界锚定权重。

    - method='equal'：以等权 W/n 为锚点；
    - method='inv_vol'：以限制最大/最小比 <= max_vol_ratio 的逆波动率权重为锚点；
    - raw_weights 为空或 band <= 0：直接返回锚点权重（仍受 max_single_weight 上限约束）；
    - 严格校验 total_weight / band / max_single_weight 为有限数值，绝不将 NaN 洗白为满仓。
    """
    if isinstance(total_weight, bool) or not math.isfinite(float(total_weight)):
        raise ValueError(f'non-finite total_weight: {total_weight!r}')
    if isinstance(band, bool) or not math.isfinite(float(band)):
        raise ValueError(f'non-finite band: {band!r}')
    if isinstance(max_single_weight, bool) or not math.isfinite(float(max_single_weight)) or float(max_single_weight) <= 0:
        raise ValueError(f'invalid max_single_weight: {max_single_weight!r}')

    uniq = list(dict.fromkeys(symbols))
    n = len(uniq)
    single_cap = min(1.0, float(max_single_weight))
    W = max(0.0, min(1.0, float(total_weight), n * single_cap))
    if n == 0 or W <= 1e-9:
        return {}

    if method == 'inv_vol' and vols:
        known = [float(vols[s]) for s in uniq if s in vols and not isinstance(vols[s], bool)
                 and math.isfinite(float(vols[s])) and float(vols[s]) > 0]
        med_vol = st.median(known) if known else float(default_vol_pct)
        v_floor = max(1e-6, float(inv_vol_floor_pct))
        inv = []
        for s in uniq:
            v_raw = vols.get(s)
            v_ok = (v_raw is not None and not isinstance(v_raw, bool)
                    and math.isfinite(float(v_raw)) and float(v_raw) > 0)
            v_val = float(v_raw) if v_ok else med_vol
            inv.append(1.0 / max(v_val, v_floor))
        min_inv = min(inv)
        # 限制单一低波标的相对高波标的权重倍率上限，避免重现“重仓低波弱势股、轻仓高波强势股”
        cap = min_inv * max(1.0, float(max_vol_ratio))
        inv = [min(x, cap) for x in inv]
        s_inv = sum(inv)
        anchors = [W * x / s_inv for x in inv] if s_inv > 0 else [W / n] * n
        # 锚点本身也投影到 [0, single_cap]，确保 inv_vol 绝不击穿 max_single_weight
        if any(a > single_cap + 1e-12 for a in anchors):
            anchors = _project_bounded_simplex(anchors, [0.0] * n, [single_cap] * n, W)
    else:
        anchors = [W / n] * n

    # 确保所有分支统一执行防超 single_cap / 超 1 舍入修正
    if raw_weights is None or band <= 0:
        proj = list(anchors)
    else:
        b = max(0.0, min(1.0, float(band)))
        low = [max(0.0, a * (1.0 - b)) for a in anchors]
        high = [min(single_cap, a * (1.0 + b)) for a in anchors]

        raw_vals = []
        for s in uniq:
            rv = raw_weights.get(s, 0.0)
            if rv is None or isinstance(rv, bool) or not math.isfinite(float(rv)):
                raw_vals.append(0.0)
            else:
                raw_vals.append(max(0.0, float(rv)))
        raw_sum = sum(raw_vals)
        if raw_sum > 0:
            scaled = [W * v / raw_sum for v in raw_vals]
        else:
            scaled = list(anchors)

        proj = _project_bounded_simplex(scaled, low, high, W)
    # 舍入后保证权重和绝不超过 1.0 且单标的不超过 single_cap
    rounded = [min(single_cap, round(w, 6)) for w in proj]
    over = round(sum(rounded) - 1.0, 6)
    if over > 0:
        idx = max(range(n), key=lambda i: rounded[i])
        rounded[idx] = max(0.0, round(rounded[idx] - over, 6))
    return {s: w for s, w in zip(uniq, rounded) if w > 0}


def should_hold_no_trade(
    current_weights: dict[str, float],
    target_weights: dict[str, float],
    *,
    max_delta_w: float = 0.05,
    max_sym_delta: float = 0.03,
    eps: float = 1e-4,
) -> bool:
    """无交易死区判断：无增删标的且总仓位/单标的漂移均小于阈值时，维持现仓不交易。"""
    cur = {s: float(w) for s, w in (current_weights or {}).items() if float(w) > eps}
    tgt = {s: float(w) for s, w in (target_weights or {}).items() if float(w) > eps}
    if set(cur) != set(tgt):
        return False   # 只要涉及新增买入或清仓退出，立即放行，绝不阻断排雷与止损
    if not cur and not tgt:
        return True
    delta_total = abs(sum(tgt.values()) - sum(cur.values()))
    max_single = max((abs(tgt[s] - cur[s]) for s in cur), default=0.0)
    return delta_total < max_delta_w and max_single < max_sym_delta


def _extract_features(ctx: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, dict[str, str]]]:
    """从引擎快照 ctx 中解析各标的与 MARKET 的最新数值特征及对应 fact id。"""
    feats: dict[str, dict[str, float]] = {}
    market: dict[str, float] = {}
    fids: dict[str, dict[str, str]] = {}
    # evidence 已按 (-available, id) 排好序，先遇到的是最新有效事实
    for e in (ctx.get('evidence') or []):
        subj = e.get('subject')
        metric = e.get('metric')
        if not subj or not metric:
            continue
        try:
            val = float(e['value'])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        eid = e.get('id')
        if subj == 'MARKET':
            if metric not in market:
                market[metric] = val
                if eid:
                    fids.setdefault('MARKET', {})[metric] = eid
        else:
            d = feats.setdefault(subj, {})
            if metric not in d:
                d[metric] = val
                if eid:
                    fids.setdefault(subj, {})[metric] = eid
    return feats, market, fids


def _account_weights(ctx: dict[str, Any]) -> dict[str, float]:
    """按当前账户快照计算各标的实际市值权重。"""
    acct = ctx.get('account') or {}
    eq = float(acct.get('equity') or 0.0)
    if not math.isfinite(eq) or eq <= 0:
        return {}
    prices = acct.get('prices') or {}
    positions = acct.get('positions') or {}
    out = {}
    for sym, qty in positions.items():
        q = float(qty or 0.0)
        px = float(prices.get(sym, 0.0) or 0.0)
        if q > 0 and px > 0:
            out[sym] = q * px / eq
    return out


def _cross_sectional_pct(values: dict[str, float]) -> dict[str, float]:
    """横截面百分位排名（0..1，越大越强；并列取平均秩）。"""
    if not values:
        return {}
    if len(values) == 1:
        return {next(iter(values)): 1.0}
    items = sorted(values.items(), key=lambda kv: (kv[1], kv[0]))
    n = len(items)
    out = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and items[j + 1][1] == items[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j)
        pct = avg_rank / (n - 1)
        for k in range(i, j + 1):
            out[items[k][0]] = pct
        i = j + 1
    return out


class QuantCoreStrategy:
    """市场无关的纯量化多体制底座策略。

    核心原则：
    - 现金是唯一的系统性防御工具，绝不为了“低波动”而配置负动量资产；
    - 用风险调整动量（ram7/ram30）+ 路径效率（eff14）识别高质量趋势；
    - 结合波动率自适应止损（dd30_z）、持仓缓冲（hold_buffer）和无交易死区降低无效换手。
    """

    def __init__(
        self,
        *,
        profile: str | MarketProfile = 'crypto_24x7',
        top_k: int = 5,
        hold_buffer: int = 2,
        weight_method: str = 'equal',
        use_regime_sizing: bool = True,
        use_no_trade_zone: bool = True,
        min_qv_musd: float | None = None,
        max_dd_z: float = -3.5,
        max_single_weight: float = 0.25,
        no_trade_delta_w: float = 0.05,
        no_trade_sym_delta: float = 0.03,
        eff_entry_min: float = 0.10,
        hold_z7d_floor: float = -0.50,
        hold_z7d_trend_floor: float = -0.80,
        target_vol_pct: float | None = ...,  # type: ignore[assignment]
        assumed_corr: float = 0.50,
    ):
        self.profile = resolve_profile(profile)
        self.top_k = max(1, int(top_k))
        self.hold_buffer = max(0, int(hold_buffer))
        self.weight_method = weight_method
        self.use_regime_sizing = bool(use_regime_sizing)
        self.use_no_trade_zone = bool(use_no_trade_zone)
        self.min_qv_musd = float(self.profile.min_qv_musd if min_qv_musd is None else min_qv_musd)
        self.max_dd_z = float(max_dd_z)
        self.max_single_weight = float(max_single_weight)
        self.no_trade_delta_w = float(no_trade_delta_w)
        self.no_trade_sym_delta = float(no_trade_sym_delta)
        self.eff_entry_min = float(eff_entry_min)
        self.hold_z7d_floor = float(hold_z7d_floor)
        self.hold_z7d_trend_floor = float(hold_z7d_trend_floor)
        if target_vol_pct is ...:
            self.target_vol_pct = self.profile.target_vol_pct
        else:
            self.target_vol_pct = float(target_vol_pct) if target_vol_pct is not None else None
        self.assumed_corr = max(0.0, min(1.0, float(assumed_corr)))

    def _z7d(self, f: dict[str, float]) -> float | None:
        return _calc_z7d(
            f,
            periods_per_year=self.profile.periods_per_year,
            short_window=self.profile.short_window,
            vol_floor_pct=self.profile.vol_floor_pct,
        )

    def analyze(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """计算当天的市场体制、候选得分、入选名单、目标总仓位与建议权重。"""
        universe = list((ctx.get('mandate') or {}).get('universe') or [])
        feats, market, fids = _extract_features(ctx)
        acct = ctx.get('account') or {}
        stale_prices = set(acct.get('stale_prices') or [])
        cur_w = _account_weights(ctx)
        held = {s for s, w in cur_w.items() if w > 1e-4}
        held_all = {
            s for s, q in (acct.get('positions') or {}).items()
            if isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(float(q)) and float(q) > 0
        } | held

        def is_tradable(s: str) -> bool:
            if s in stale_prices:
                return False
            f = feats.get(s) or {}
            return ('qv24_musd' not in f) or (f['qv24_musd'] >= self.min_qv_musd)

        # 先过滤停牌与零流动性死币再做横截面排名，避免死币挤掉健康旧持仓排位
        tradable_uni = [s for s in universe if is_tradable(s)]
        eff_top_k = min(self.top_k, max(1, len(tradable_uni)))

        # 提取可用特征；若池内存在 ram7 则对缺 ram7 的晚上市标的按 default_vol_pct 统一换算量纲，防止原始小数混排
        ram7 = {}
        ram30 = {}
        eff14 = {}
        vols = {}
        has_any_ram7 = any('ram7' in (feats.get(s) or {}) for s in tradable_uni)
        fallback_vol = max(self.profile.default_vol_pct, self.profile.vol_floor_pct)
        for s in tradable_uni:
            f = feats.get(s) or {}
            if 'ram7' in f:
                ram7[s] = f['ram7']
            elif 'ret7d_closed' in f:
                ram7[s] = (f['ret7d_closed'] * 100.0 / fallback_vol) if has_any_ram7 else f['ret7d_closed']
            if 'ram30' in f:
                ram30[s] = f['ram30']
            elif 'ret30d_pct' in f:
                ram30[s] = f['ret30d_pct']
            if 'eff14' in f:
                eff14[s] = f['eff14']
            if 'vol30_pct' in f and f['vol30_pct'] > 0:
                vols[s] = f['vol30_pct']

        p_ram7 = _cross_sectional_pct(ram7)
        p_ram30 = _cross_sectional_pct(ram30)
        p_eff14 = _cross_sectional_pct(eff14)

        scores: dict[str, float] = {}
        for s in tradable_uni:
            if s not in p_ram7:
                continue
            w_sum = 0.50
            sc = 0.50 * p_ram7[s]
            if s in p_ram30:
                sc += 0.30 * p_ram30[s]
                w_sum += 0.30
            if s in p_eff14:
                sc += 0.20 * p_eff14[s]
                w_sum += 0.20
            scores[s] = round(sc / w_sum, 4)

        ranked = [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        rank_pos = {s: idx for idx, s in enumerate(ranked, 1)}

        def is_hard_stop(s: str) -> bool:
            if not is_tradable(s):
                return True
            f = feats.get(s) or {}
            return 'dd30_z' in f and f['dd30_z'] <= self.max_dd_z

        def trend_ok_entry(s: str) -> bool:
            f = feats.get(s) or {}
            if is_hard_stop(s):
                return False
            r7 = f.get('ret7d_closed')
            if r7 is None or r7 <= 0:
                return False
            # 过滤接近 0 的纯随机游走弱反弹（14 日布朗游走期望 |eff|≈0.27）
            if 'eff14' in f and f['eff14'] <= self.eff_entry_min:
                return False
            return True

        def trend_ok_hold(s: str) -> bool:
            # 施密特滞回 + 无量纲波动率标准差尺度：消除高波误杀与低波漏杀的量纲错配
            f = feats.get(s) or {}
            if is_hard_stop(s):
                return False
            if 'eff14' in f and f['eff14'] < -0.15:
                return False
            z7 = self._z7d(f)
            r30 = f.get('ret30d_pct')
            if z7 is not None:
                return (z7 > self.hold_z7d_floor) or (r30 is not None and r30 > 0 and z7 > self.hold_z7d_trend_floor)
            r7 = f.get('ret7d_closed', 0.0)
            return (r7 > 0) or (r30 is not None and r30 > 0 and r7 > -0.05)

        # 1) 保留仍在缓冲带内且趋势未破的旧持仓
        selected: list[str] = []
        max_keep_rank = eff_top_k + self.hold_buffer
        for s in ranked:
            if s in held and rank_pos[s] <= max_keep_rank and trend_ok_hold(s):
                selected.append(s)
                if len(selected) >= eff_top_k:
                    break
        # 2) 按综合得分补齐新合格标的
        for s in ranked:
            if len(selected) >= eff_top_k:
                break
            if s not in selected and trend_ok_entry(s):
                selected.append(s)

        # 3) 市场广度与总仓位计算（防御靠现金，不靠低波弱势股）
        if 'breadth_7d_pct' in market:
            b7 = market['breadth_7d_pct']
        else:
            r7s = [feats[s]['ret7d_closed'] for s in tradable_uni if s in feats and 'ret7d_closed' in feats[s]]
            b7 = (100.0 * sum(1 for x in r7s if x > 0) / len(r7s)) if r7s else 50.0
        b30 = market.get('breadth_30d_pct', b7)
        avg_breadth = 0.5 * (b7 + b30)

        if avg_breadth >= 60.0:
            regime = 'bull'
        elif b7 >= 35.0 or (market.get('mkt_dispersion_7d_pct', 0.0) >= self.profile.dispersion_threshold_pct and len(selected) >= 2):
            regime = 'dispersion'
        elif len(selected) >= 1:
            regime = 'defensive'
        else:
            regime = 'bear'

        est_port_vol = None
        eff_corr = None
        single_cap_total = min(1.0, len(selected) * self.max_single_weight)
        if not selected:
            W = 0.0
        elif not self.use_regime_sizing:
            W = round(single_cap_total, 4)
        else:
            # 广度越弱、合格正趋势标的越少，总风险敞口越低，余下全部留现金
            breadth_scale = max(0.30, min(1.0, avg_breadth / 55.0))
            opp_scale = min(1.0, len(selected) / float(eff_top_k))
            raw_w = min(single_cap_total, max(opp_scale * breadth_scale, 0.15))
            # 当广度强势（>=60%）且满额入选时允许达到单标上限约束下的最大敞口（绝不击穿 max_single_weight）
            if avg_breadth >= 60.0 and len(selected) >= eff_top_k:
                raw_w = single_cap_total
            # 跨资产组合波动率目标上限（优先使用实时样本相关性 mkt_avg_corr_30d 替代静态假设）
            sel_vols = [vols[s] for s in selected if s in vols and vols[s] > 0]
            if sel_vols:
                n_sel = len(sel_vols)
                avg_v = st.mean(sel_vols)
                raw_corr = market.get('mkt_avg_corr_30d', self.assumed_corr)
                eff_corr = max(0.0, min(0.95, float(raw_corr)))
                port_vol_full = avg_v * math.sqrt((1.0 + (n_sel - 1) * eff_corr) / n_sel)
                if self.target_vol_pct is not None and self.target_vol_pct > 0:
                    vol_cap = min(1.0, self.target_vol_pct / max(port_vol_full, 1e-6))
                    raw_w = min(raw_w, vol_cap)
                est_port_vol = round(port_vol_full * raw_w, 1)
            W = round(min(raw_w, single_cap_total), 4)

        weights = anchored_weights(
            selected, W, method=self.weight_method, vols=vols,
            max_single_weight=self.max_single_weight,
            inv_vol_floor_pct=self.profile.inv_vol_floor_pct,
            default_vol_pct=self.profile.default_vol_pct,
        )
        # 为全部真实持仓（含微尘与缺价持仓）精确判定与量化逻辑完全一致的状态，与台账 100% 同源
        hold_statuses: dict[str, str] = {}
        for s in held_all:
            f = feats.get(s) or {}
            z7 = self._z7d(f)
            r7 = f.get('ret7d_closed')
            if is_hard_stop(s):
                hold_statuses[s] = 'hard_stop_breached'
            elif not trend_ok_hold(s):
                hold_statuses[s] = 'trend_broken'
            elif (s not in rank_pos) or (rank_pos[s] > max_keep_rank):
                hold_statuses[s] = 'rotate_out'
            elif (z7 is not None and z7 <= 0) or (z7 is None and r7 is not None and r7 <= 0):
                hold_statuses[s] = 'normal_pullback'
            else:
                hold_statuses[s] = 'trend_intact'
        right_side_ok = sorted(s for s in tradable_uni if trend_ok_entry(s) or hold_statuses.get(s) == 'rotate_out')

        # 收集核心依据 fact id
        ev_ids: list[str] = []
        for mk in ('breadth_7d_pct', 'breadth_30d_pct', 'mkt_median_ret7d_pct'):
            if mk in fids.get('MARKET', {}):
                ev_ids.append(fids['MARKET'][mk])
        for s in selected:
            sf = fids.get(s) or {}
            for m in ('ret7d_closed', 'ram7', 'eff14', 'dd30_z'):
                if m in sf:
                    ev_ids.append(sf[m])

        return dict(
            profile=self.profile.name,
            regime=regime,
            breadth_7d_pct=round(b7, 1),
            breadth_30d_pct=round(b30, 1),
            selected=selected,
            total_weight=round(sum(weights.values()), 4),
            est_port_vol_pct=est_port_vol,
            eff_corr=(round(eff_corr, 3) if eff_corr is not None else None),
            weights=weights,
            vols=vols,
            current_weights=cur_w,
            hold_statuses=hold_statuses,
            right_side_ok=right_side_ok,
            hard_stop_symbols=sorted(s for s in universe if is_hard_stop(s)),
            evidence_ids=ev_ids[:24],
            top_candidates=[
                dict(
                    symbol=s,
                    score=scores[s],
                    ram7=feats.get(s, {}).get('ram7'),
                    ret7d_z=(round(self._z7d(feats.get(s, {})), 2) if self._z7d(feats.get(s, {})) is not None else None),
                    eff14=feats.get(s, {}).get('eff14'),
                    dd30_z=feats.get(s, {}).get('dd30_z'),
                    qv_ratio=feats.get(s, {}).get('qv_ratio'),
                    eligible_entry=trend_ok_entry(s),
                    held=(s in held),
                )
                for s in ranked[:8]
            ],
        )

    def propose(self, ctx: dict[str, Any], *, analysis: dict[str, Any] | None = None) -> dict[str, Any]:
        """生成精简的结构化量化提案，供 AI 决策器作为底座参考。"""
        a = analysis if analysis is not None else self.analyze(ctx)
        return dict(
            profile=a['profile'],
            regime=a['regime'],
            breadth_7d_pct=a['breadth_7d_pct'],
            breadth_30d_pct=a['breadth_30d_pct'],
            suggested_total_weight=a['total_weight'],
            suggested_cash_pct=round((1.0 - a['total_weight']) * 100, 1),
            est_port_vol_pct=a['est_port_vol_pct'],
            eff_corr=a['eff_corr'],
            suggested_targets=[dict(symbol=s, weight=w) for s, w in a['weights'].items()],
            top_candidates=a['top_candidates'],
            note='纯量价底座参考（未看新闻/宏观事件）：现金为防御工具；零新闻覆盖属中性不构成否决强趋势理由，无负面新闻亦不豁免技术破位止损。',
        )

    async def __call__(self, ctx: dict[str, Any]) -> Decision:
        acct = ctx.get('account') or {}
        eq = float(acct.get('equity') or 0.0) if acct else 1.0
        if acct and (not math.isfinite(eq) or eq <= 0.0):
            return Decision('wait', '账户权益非正或非法，停止生成新调仓指令。')
        a = self.analyze(ctx)
        if self.use_no_trade_zone and should_hold_no_trade(
            a['current_weights'], a['weights'],
            max_delta_w=self.no_trade_delta_w, max_sym_delta=self.no_trade_sym_delta,
        ):
            return Decision('wait', f"体制={a['regime']}，当前持仓与量化目标在无交易死区内，维持现仓。")

        targets = [Target(s, w) for s, w in a['weights'].items()]
        if not targets:
            return Decision(
                'publish',
                f"体制={a['regime']}（广度7d={a['breadth_7d_pct']}%），无合格正趋势标的，清仓全现金防御。",
                target=[],
                why_better='全池无满足正风险调整动量与路径效率的标的，以现金防御优于持有下跌资产。',
                evidence=a['evidence_ids'],
                rejudge_if='出现满足正风险调整动量与正路径效率的新候选标的。',
            )
        syms_txt = ', '.join(f'{s}:{w:.2f}' for s, w in a['weights'].items())
        return Decision(
            'publish',
            f"体制={a['regime']}（广度7d={a['breadth_7d_pct']}%），按风险调整动量+效率选币并{self.weight_method}配重（总权 {a['total_weight']:.2f}）：{syms_txt}",
            target=targets,
            why_better=f"相对现仓，组合聚焦高风险调整动量与正向路径效率标的，并用现金（{(1 - a['total_weight']) * 100:.0f}%）承担系统性防御。",
            evidence=a['evidence_ids'],
            rejudge_if='入选标的趋势效率转负、触发波动率自适应回撤止损，或全市场广度显著恶化。',
        )


class StrategyOverlay:
    """AI 决策叠加层：注入量化提案 + Thesis Ledger，并施加可选锚定配重约束与无交易死区。"""

    def __init__(
        self,
        base_planner,
        *,
        quant_core: QuantCoreStrategy | None = None,
        inject_quant_proposal: bool = False,
        weight_mode: str = 'free',
        weight_band: float = 0.35,
        no_trade_zone: bool = False,
        no_trade_delta_w: float = 0.05,
        no_trade_sym_delta: float = 0.03,
        max_names: int | None = None,
        sanitize_evidence: bool = False,
        enforce_hard_risk: bool = False,
        event_alpha_cap: float = 0.10,
        audit_path: str | Path | None = None,
    ):
        if weight_mode not in ('free', 'equal', 'anchored_equal', 'anchored_inv_vol'):
            raise ValueError(f'unsupported weight_mode: {weight_mode}')
        self.base_planner = base_planner
        self.quant_core = quant_core or QuantCoreStrategy()
        self.inject_quant_proposal = bool(inject_quant_proposal)
        self.weight_mode = weight_mode
        self.weight_band = float(weight_band)
        self.no_trade_zone = bool(no_trade_zone)
        self.no_trade_delta_w = float(no_trade_delta_w)
        self.no_trade_sym_delta = float(no_trade_sym_delta)
        self.max_names = int(max_names) if max_names is not None and int(max_names) > 0 else None
        self.sanitize_evidence = bool(sanitize_evidence)
        self.enforce_hard_risk = bool(enforce_hard_risk)
        self.event_alpha_cap = max(0.0, min(1.0, float(event_alpha_cap)))
        self.audit_path = Path(audit_path) if audit_path else None
        self.thesis_ledger: dict[str, dict[str, Any]] = {}
        # 仅作待成交意向缓存，待实际持仓落地后再绑定实际入场价，防被拒/未成交污染台账
        self._pending_thesis: dict[str, dict[str, Any]] = {}
        # 记录已合并入加权均价的买单指纹，防加仓/部分成交均价漂移
        self._applied_fills: set[tuple[Any, ...]] = set()
        # 双轨差异留痕：保留每轮 AI 原始决策与 Overlay 改写后的最终决策
        self.audit_log: list[dict[str, Any]] = []

    def _sync_thesis_view(self, ctx: dict[str, Any], analysis: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """基于当前实际持仓与成交明细刷新 Thesis Ledger（滚动更新加权入场均价并对齐量化持仓状态）。"""
        acct = ctx.get('account') or {}
        prices = acct.get('prices') or {}
        positions = acct.get('positions') or {}
        mem = ctx.get('memory') or {}
        # 优先使用 memory.day（strict_anon 下已转为相对虚拟天 1..60，杜绝 Unix 天数泄漏）
        cur_day = int(mem['day']) if isinstance(mem.get('day'), int) else ((ctx.get('as_of') or 0) // 24 - 1)
        held = {s: float(q) for s, q in positions.items() if float(q or 0) > 0}
        # 清理已清仓的旧持仓记录
        for s in list(self.thesis_ledger):
            if s not in held:
                self.thesis_ledger.pop(s, None)
        # 收集尚未消费的新买入成交（按时间顺序用于滚动更新加权入场均价）
        new_buys: dict[str, list[tuple[float, float]]] = {}
        for fl in (mem.get('fills_recent') or []):
            if fl.get('side') != 'buy' or fl.get('symbol') not in held:
                continue
            fp = (
                ('fid', fl['fill_id'])
                if fl.get('fill_id') is not None
                else (fl.get('day'), fl.get('symbol'), fl.get('side'), fl.get('qty'), fl.get('price'))
            )
            if fp in self._applied_fills:
                continue
            try:
                qf = float(fl.get('qty') or 0.0)
                pxf = float(fl.get('price') or 0.0)
                if qf > 0 and pxf > 0:
                    new_buys.setdefault(fl['symbol'], []).append((qf, pxf))
                    self._applied_fills.add(fp)
            except (TypeError, ValueError):
                continue

        a = analysis if analysis is not None else self.quant_core.analyze(ctx)
        hold_statuses = a.get('hold_statuses') or {}
        view = []
        feats, _, _ = _extract_features(ctx)
        for s in sorted(held):
            cur_qty = held[s]
            px = float(prices.get(s, 0.0) or 0.0)
            rec = self.thesis_ledger.get(s)
            buys_s = new_buys.get(s) or []
            if rec is None:
                pend = self._pending_thesis.pop(s, None) or {}
                if buys_s:
                    tot_q = sum(q for q, _ in buys_s)
                    ep_real = sum(q * p for q, p in buys_s) / tot_q if tot_q > 0 else px
                else:
                    ep_real = px
                rec = dict(
                    symbol=s,
                    entry_day=cur_day,
                    entry_price=round(ep_real, 8),
                    tracked_qty=cur_qty,
                    entry_thesis=pend.get('entry_thesis', ''),
                    invalidation_rule=pend.get('invalidation_rule', ''),
                )
                self.thesis_ledger[s] = rec
            else:
                pend = self._pending_thesis.pop(s, None)
                if pend and pend.get('invalidation_rule'):
                    rec['invalidation_rule'] = pend['invalidation_rule']
                # 加仓/部分成交滚动重算加权入场均价
                if buys_s:
                    add_q = sum(q for q, _ in buys_s)
                    add_cost = sum(q * p for q, p in buys_s)
                    old_q = max(0.0, float(rec.get('tracked_qty') or 0.0))
                    old_ep = float(rec.get('entry_price') or px)
                    # 若当前总持仓已包含本批新买，旧持仓基数取 min(old_q, max(0, cur_qty - add_q))
                    base_q = min(old_q, max(0.0, cur_qty - add_q))
                    if base_q + add_q > 0:
                        rec['entry_price'] = round((base_q * old_ep + add_cost) / (base_q + add_q), 8)
                rec['tracked_qty'] = cur_qty
            ep = float(rec.get('entry_price') or 0.0)
            unreal = round((px / ep - 1) * 100, 2) if ep > 0 and px > 0 else None
            sf = feats.get(s) or {}
            z7 = self.quant_core._z7d(sf)
            eff = sf.get('eff14')
            ddz = sf.get('dd30_z')
            view.append(dict(
                symbol=s,
                entry_day=rec['entry_day'],
                held_days=max(0, cur_day - int(rec['entry_day'])),
                entry_price=ep,
                cur_price=px,
                unrealized_pct=unreal,
                ret7d_z=(round(z7, 2) if z7 is not None else None),
                eff14=(round(eff, 3) if eff is not None else None),
                dd30_z=(round(ddz, 2) if ddz is not None else None),
                hold_status=hold_statuses.get(s, 'trend_broken'),
                entry_thesis=rec.get('entry_thesis', ''),
                invalidation_rule=rec.get('invalidation_rule', ''),
            ))
        return view

    def _record_pending_thesis(self, decision: Decision) -> None:
        if decision.action != 'publish':
            return
        valid_tgt = []
        for t in (decision.target or []):
            if not isinstance(t, Target) or isinstance(t.weight, bool) or not isinstance(t.weight, (int, float)):
                continue
            w = float(t.weight)
            if math.isfinite(w) and w > 0:
                valid_tgt.append((t.symbol, w))
        base_why = (decision.why_better or decision.reason or '')[:220]
        base_inv = (decision.rejudge_if or '')[:220]
        self._pending_thesis = {
            s: dict(
                entry_thesis=f'{s}(target={w:.2f}): {base_why}'[:260],
                invalidation_rule=base_inv,
            )
            for s, w in sorted(valid_tgt)
        }

    def _record_audit(self, ctx: dict[str, Any], raw_dec: Decision, final_dec: Decision, mods: list[str]) -> None:
        def _dump_tgt(d: Decision) -> list[dict[str, Any]]:
            out = []
            for t in (d.target or []):
                if isinstance(t, Target):
                    w = t.weight
                    out.append(dict(symbol=t.symbol, weight=(w if isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(float(w)) else str(w))))
            return out

        rec = dict(
            as_of=ctx.get('as_of'),
            revision=ctx.get('revision'),
            raw_action=raw_dec.action,
            final_action=final_dec.action,
            raw_target=_dump_tgt(raw_dec),
            final_target=_dump_tgt(final_dec),
            modifications=list(mods),
        )
        self.audit_log.append(rec)
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.audit_path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')

    def _is_decision_valid_for_engine(self, decision: Decision, ctx: dict[str, Any]) -> bool:
        """与 ResearchEngine._check() 同源的只读预检：确保违规决策原样直通引擎拒收，绝不静默洗白或污染台账。"""
        if not isinstance(decision, Decision) or decision.action not in ('work', 'wait', 'publish'):
            return False
        if not isinstance(decision.reason, str) or not (0 < len(decision.reason.strip()) <= 2000):
            return False
        as_of = int(ctx.get('as_of') or 0)
        if decision.review_at is not None and (type(decision.review_at) is not int or decision.review_at <= as_of):
            return False
        if not isinstance(decision.add, (list, tuple)) or not isinstance(decision.cancel, (list, tuple)):
            return False
        if len(decision.add) + len(decision.cancel) > 16 or (decision.action != 'work' and (decision.add or decision.cancel)):
            return False
        if not isinstance(decision.why_better, str) or len(decision.why_better) > 2000:
            return False
        if not isinstance(decision.rejudge_if, str) or len(decision.rejudge_if) > 2000:
            return False
        if not isinstance(decision.evidence, (list, tuple)) or len(decision.evidence) > 256:
            return False
        if any(not isinstance(x, str) for x in decision.evidence):
            return False
        if not isinstance(decision.target, (list, tuple)):
            return False
        tg = list(decision.target)
        if tg and decision.action != 'publish':
            return False
        if decision.action == 'publish':
            uni = set((ctx.get('mandate') or {}).get('universe') or [])
            seen = set()
            total = 0.0
            for t in tg:
                if not isinstance(t, Target):
                    return False
                if t.symbol not in uni or t.symbol in seen:
                    return False
                seen.add(t.symbol)
                w = t.weight
                if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)) or not (0.0 <= float(w) <= 1.0):
                    return False
                total += float(w)
            if total > 1.0 + 1e-9:
                return False
            if tg and not (0 < len(decision.why_better.strip()) <= 2000):
                return False
            live_ids = {e.get('id') for e in (ctx.get('evidence') or []) if isinstance(e, dict) and e.get('id')}
            if any(x not in live_ids for x in decision.evidence):
                return False
            if not tg:
                acct = ctx.get('account') or {}
                held = any(float(q or 0) > 0 for q in (acct.get('positions') or {}).values())
                if held and not (0 < len(decision.why_better.strip()) <= 2000):
                    return False
        return True

    async def __call__(self, ctx: dict[str, Any]) -> Decision:
        analysis = self.quant_core.analyze(ctx) if (self.inject_quant_proposal or self.enforce_hard_risk) else None
        call_ctx = ctx
        if self.inject_quant_proposal:
            thesis_view = self._sync_thesis_view(ctx, analysis=analysis)
            call_ctx = dict(ctx)
            call_ctx['quant_proposal'] = self.quant_core.propose(ctx, analysis=analysis)
            call_ctx['thesis_ledger'] = thesis_view

        raw_decision = await self.base_planner(call_ctx)
        if not isinstance(raw_decision, Decision):
            return raw_decision
        decision = raw_decision
        mods: list[str] = []

        # 0) wait / work 路径：不洗白非法决策；但开启硬风控且合法 wait 持有硬止损/死币标的时穿透强制退出
        if decision.action != 'publish':
            if (
                decision.action == 'wait'
                and self.enforce_hard_risk
                and self._is_decision_valid_for_engine(decision, ctx)
            ):
                a = analysis if analysis is not None else self.quant_core.analyze(ctx)
                hard_ban = set(a.get('hard_stop_symbols') or [])
                acct_pos = (ctx.get('account') or {}).get('positions') or {}
                breached = sorted(
                    s for s, q in acct_pos.items()
                    if isinstance(q, (int, float)) and not isinstance(q, bool) and float(q) > 0 and s in hard_ban
                )
                if breached:
                    cur_w = _account_weights(ctx)
                    single_lim = self.quant_core.max_single_weight
                    keep = [
                        (s, min(single_lim, round(float(w), 6)))
                        for s, w in sorted(cur_w.items())
                        if s not in hard_ban and float(w) > 1e-4
                    ]
                    tot_keep = sum(w for _, w in keep)
                    if tot_keep > 1.0 and tot_keep > 0:
                        keep = [(s, round(w / tot_keep, 6)) for s, w in keep]
                    live_ids = {e.get('id') for e in (ctx.get('evidence') or []) if isinstance(e, dict) and e.get('id')}
                    ev_ids = [eid for eid in (a.get('evidence_ids') or []) if eid in live_ids][:16]
                    forced_dec = Decision(
                        'publish',
                        f"[硬风控强制止损] 持仓 {','.join(breached)} 触发硬止损/死币/停牌红线，穿透 wait 强制退出。原判断：{(decision.reason or '')[:200]}",
                        target=[Target(s, w) for s, w in keep if w > 0],
                        why_better=f"硬风控纪律：强制剔除触发红线持仓 {','.join(breached)}，保留其余健康持仓原仓位。",
                        evidence=ev_ids,
                        rejudge_if='退出标的重新满足流动性与趋势效率条件后再评估。',
                        review_at=decision.review_at,
                    )
                    mods.append('hard_risk_forced_exit')
                    self._record_pending_thesis(forced_dec)
                    self._record_audit(ctx, raw_decision, forced_dec, mods)
                    return forced_dec
            self._record_audit(ctx, raw_decision, decision, mods)
            return decision

        # 1) 可选：克制版 evidence 过滤（默认关闭；开启时只剔除已过期 ID，绝不截断文本或伪造字段）
        if self.sanitize_evidence and isinstance(decision.evidence, (list, tuple)):
            live_ids = {e.get('id') for e in (ctx.get('evidence') or []) if isinstance(e, dict) and e.get('id')}
            orig_ev = list(decision.evidence)
            clean_ev = [x for x in orig_ev if isinstance(x, str) and x in live_ids]
            if clean_ev != orig_ev:
                mods.append('evidence_filtered')
                decision = replace(decision, evidence=clean_ev)

        # 2) 全量引擎契约预检：任何会被 engine._check() 拒收的违规决策原样直通，绝不被死区/零权裁剪洗白或污染台账
        if not self._is_decision_valid_for_engine(decision, ctx):
            self._record_audit(ctx, raw_decision, decision, ['invalid_passthrough'])
            return decision

        # 3) 先剔除显式 0 权清仓条目（Target(sym, 0.0)），防止单纯形投影把排雷清仓复活成重仓
        targets = list(decision.target or [])
        pos_targets = [t for t in targets if float(t.weight) > 0.0]
        if len(pos_targets) != len(targets):
            mods.append('zero_weight_pruned')
            targets = pos_targets
            decision = replace(decision, target=targets)

        # 4) 可选：硬风控入代码（停牌/死币/硬止损剔除 + 右侧/rotate_out 分桶 + <=event_alpha_cap + 无条件单标上限 + 总仓上限）
        core_eligible: set[str] = set()
        if self.enforce_hard_risk and targets:
            a = analysis if analysis is not None else self.quant_core.analyze(ctx)
            hard_ban = set(a.get('hard_stop_symbols') or [])
            core_eligible = set(a.get('selected') or []) | set(a.get('right_side_ok') or [])
            q_W = float(a.get('total_weight') or 0.0)
            single_lim = self.quant_core.max_single_weight

            filtered = [t for t in targets if t.symbol not in hard_ban]
            if len(filtered) != len(targets):
                mods.append('hard_risk_filtered')
                targets = filtered

            if targets:
                core_t = [t for t in targets if t.symbol in core_eligible]
                ov_t = [t for t in targets if t.symbol not in core_eligible]
                # 左侧/未右侧确认的事件试探仓合计严格封顶 event_alpha_cap（默认 10%）
                ov_sum = sum(float(t.weight) for t in ov_t)
                if ov_t and ov_sum > self.event_alpha_cap + 1e-9:
                    scale_ov = self.event_alpha_cap / ov_sum if ov_sum > 0 else 0.0
                    ov_t = [Target(t.symbol, round(float(t.weight) * scale_ov, 6)) for t in ov_t if round(float(t.weight) * scale_ov, 6) > 0]
                    mods.append('event_alpha_clamped')
                # 无条件单标上限（含 weight_mode='free' 与 max_names=None）
                capped_any = False
                new_core_t = []
                for t in core_t:
                    w = float(t.weight)
                    if w > single_lim + 1e-9:
                        capped_any = True
                        w = round(single_lim, 6)
                    new_core_t.append(Target(t.symbol, w))
                new_ov_t = []
                for t in ov_t:
                    w = float(t.weight)
                    if w > single_lim + 1e-9:
                        capped_any = True
                        w = round(single_lim, 6)
                    new_ov_t.append(Target(t.symbol, w))
                core_t, ov_t = new_core_t, new_ov_t
                if capped_any:
                    mods.append('single_weight_capped')
                # 核心桶不超过 q_W，总仓不超过 min(1.0, q_W + min(event_alpha_cap, eff_ov))
                core_sum = sum(float(t.weight) for t in core_t)
                total_capped = False
                if core_t and core_sum > q_W + 1e-9:
                    sc_c = q_W / core_sum if core_sum > 0 else 0.0
                    core_t = [Target(t.symbol, round(float(t.weight) * sc_c, 6)) for t in core_t if round(float(t.weight) * sc_c, 6) > 0]
                    total_capped = True
                targets = core_t + ov_t
                cur_tot = sum(float(t.weight) for t in targets)
                eff_ov = sum(float(t.weight) for t in ov_t)
                w_cap = min(1.0, q_W + min(self.event_alpha_cap, eff_ov))
                if cur_tot > w_cap + 1e-9 and cur_tot > 0:
                    sc_w = w_cap / cur_tot
                    targets = [Target(t.symbol, round(float(t.weight) * sc_w, 6)) for t in targets if round(float(t.weight) * sc_w, 6) > 0]
                    total_capped = True
                if total_capped:
                    mods.append('total_weight_capped')
            decision = replace(decision, target=targets)

        # 5) 可选：数量上限与有界锚定配重（开启硬风控时分桶隔离配重，绝不让锚定/等权把事件试探仓拉抬击穿上限）
        if targets:
            total_w_before = sum(float(t.weight) for t in targets)
            if self.max_names is not None and len(targets) > self.max_names:
                targets = sorted(targets, key=lambda t: (-float(t.weight), t.symbol))[:self.max_names]
                mods.append('max_names_trimmed')
            single_lim = self.quant_core.max_single_weight if self.enforce_hard_risk else 1.0
            # 开启硬风控时裁剪后不再挪用被裁标的预算放大剩余标的
            eff_total_w = sum(float(t.weight) for t in targets) if self.enforce_hard_risk else total_w_before

            def _apply_weight_mode(bucket: list[Target], bucket_total: float) -> list[Target]:
                if not bucket or bucket_total <= 1e-9:
                    return []
                b_syms = [t.symbol for t in bucket]
                raw = {t.symbol: float(t.weight) for t in bucket}
                feats, _, _ = _extract_features(ctx)
                vols = {s: feats[s]['vol30_pct'] for s in b_syms if s in feats and 'vol30_pct' in feats[s]}
                if self.weight_mode == 'equal':
                    new_w = anchored_weights(b_syms, bucket_total, None, method='equal', band=0.0, max_single_weight=single_lim)
                elif self.weight_mode == 'anchored_equal':
                    new_w = anchored_weights(b_syms, bucket_total, raw, method='equal', band=self.weight_band, max_single_weight=single_lim)
                else:
                    new_w = anchored_weights(
                        b_syms, bucket_total, raw, method='inv_vol', vols=vols, band=self.weight_band,
                        max_single_weight=single_lim,
                        inv_vol_floor_pct=self.quant_core.profile.inv_vol_floor_pct,
                        default_vol_pct=self.quant_core.profile.default_vol_pct,
                    )
                return [Target(s, new_w[s]) for s in b_syms if s in new_w]

            if self.weight_mode != 'free':
                if self.enforce_hard_risk:
                    # 分桶配重：仅核心桶执行锚定配重，事件试探桶保持原权重（严格守住 <= event_alpha_cap 与 <= single_lim）
                    core_b = [t for t in targets if t.symbol in core_eligible]
                    ov_b = [t for t in targets if t.symbol not in core_eligible]
                    core_new = _apply_weight_mode(core_b, sum(float(t.weight) for t in core_b))
                    targets = core_new + ov_b
                    over = round(sum(float(t.weight) for t in targets) - 1.0, 6)
                    if over > 0 and targets:
                        idx = max(range(len(targets)), key=lambda i: float(targets[i].weight))
                        targets[idx] = Target(targets[idx].symbol, max(0.0, round(float(targets[idx].weight) - over, 6)))
                        targets = [t for t in targets if float(t.weight) > 0]
                else:
                    targets = _apply_weight_mode(targets, eff_total_w)
                mods.append(f'weight_{self.weight_mode}')
            elif (self.max_names is not None) and (not self.enforce_hard_risk):
                sub_sum = sum(float(t.weight) for t in targets)
                eff_total = min(eff_total_w, len(targets) * single_lim)
                if sub_sum > 0:
                    scaled = [min(single_lim, round(float(t.weight) * eff_total / sub_sum, 6)) for t in targets]
                    over = round(sum(scaled) - 1.0, 6)
                    if over > 0:
                        idx = max(range(len(scaled)), key=lambda i: scaled[i])
                        scaled[idx] = max(0.0, round(scaled[idx] - over, 6))
                    targets = [Target(t.symbol, w) for t, w in zip(targets, scaled) if w > 0]
            decision = replace(decision, target=targets)

        # 6) 可选：无交易死区（仅在合法且硬风控收敛后的组合上运行，无增删标的且权重变化极小时转为 wait）
        if self.no_trade_zone:
            cur_w = _account_weights(ctx)
            tgt_w = {t.symbol: float(t.weight) for t in (decision.target or []) if float(t.weight) > 0}
            if should_hold_no_trade(cur_w, tgt_w, max_delta_w=self.no_trade_delta_w, max_sym_delta=self.no_trade_sym_delta):
                wait_dec = Decision(
                    'wait',
                    f"[无交易死区] 目标与现仓差异微小，维持现仓。原判断：{(decision.reason or '')[:300]}",
                    review_at=decision.review_at,
                )
                mods.append('no_trade_zone_wait')
                self._record_audit(ctx, raw_decision, wait_dec, mods)
                return wait_dec

        self._record_pending_thesis(decision)
        self._record_audit(ctx, raw_decision, decision, mods)
        return decision
