"""通用策略模块与标准化特征面板的离线回归测试。"""
import math
import unittest

from zhiheng.contracts import Decision, Target
from zhiheng.strategy import (
    QuantCoreStrategy,
    StrategyOverlay,
    anchored_weights,
    should_hold_no_trade,
)
from zhiheng.worlddata import WorldData


def make_linear_series(start_day, n_days, start_px, daily_ret):
    px = start_px
    out = {}
    for i in range(n_days):
        out[start_day + i] = str(round(px, 6))
        px *= (1.0 + daily_ret)
    return out


def make_zigzag_series(start_day, n_days, base_px, amp=0.10):
    out = {}
    for i in range(n_days):
        px = base_px * (1.0 + amp if i % 2 == 0 else 1.0 - amp)
        out[start_day + i] = str(round(px, 6))
    return out


class AnchoredWeightsTests(unittest.TestCase):
    def test_equal_and_bounded_simplex_projection(self):
        # 极端 AI 原始权重（1% 蚂蚁仓 vs 30% 单边赌注）必须被压回 [0.65*eq, 1.35*eq]，且总仓位守恒
        raw = {'A': 0.30, 'B': 0.08, 'C': 0.01, 'D': 0.01}
        w = anchored_weights(['A', 'B', 'C', 'D'], 0.40, raw, method='equal', band=0.35)
        self.assertAlmostEqual(sum(w.values()), 0.40, places=5)
        for s, val in w.items():
            self.assertGreaterEqual(val, 0.10 * 0.65 - 1e-5, f'{s} 低于下界')
            self.assertLessEqual(val, 0.10 * 1.35 + 1e-5, f'{s} 高于上界')
        self.assertGreater(w['A'], w['C'])

    def test_six_names_full_exposure_never_exceeds_one(self):
        # B08 回归：6 标的满仓 1.00 时四舍五入不得超过 1.0
        syms = [f'S{i}' for i in range(6)]
        raw = {s: 1.0 / 6 for s in syms}
        for method in ('equal', 'inv_vol'):
            w = anchored_weights(syms, 1.0, raw, method=method, vols={s: 50.0 + i for i, s in enumerate(syms)}, band=0.35)
            self.assertLessEqual(sum(w.values()), 1.0)
            self.assertGreater(sum(w.values()), 0.999)

    def test_inv_vol_respects_max_vol_ratio_cap(self):
        vols = {'LOW': 20.0, 'HIGH': 200.0}
        w = anchored_weights(['LOW', 'HIGH'], 0.50, None, method='inv_vol', vols=vols, band=0.0, max_vol_ratio=2.5)
        self.assertAlmostEqual(sum(w.values()), 0.50, places=5)
        self.assertLessEqual(w['LOW'] / w['HIGH'], 2.501)
        self.assertGreater(w['LOW'], w['HIGH'])

    def test_zero_weight_or_empty_returns_empty(self):
        self.assertEqual(anchored_weights([], 0.5), {})
        self.assertEqual(anchored_weights(['A', 'B'], 0.0), {})


class NoTradeZoneTests(unittest.TestCase):
    def test_blocks_small_drift_but_allows_entry_and_exit(self):
        self.assertTrue(should_hold_no_trade({'A': 0.20, 'B': 0.20}, {'A': 0.21, 'B': 0.19}))
        self.assertFalse(should_hold_no_trade({'A': 0.20, 'B': 0.20}, {'A': 0.23, 'B': 0.23}))
        self.assertFalse(should_hold_no_trade({'A': 0.20}, {'A': 0.20, 'B': 0.02}))
        self.assertFalse(should_hold_no_trade({'A': 0.20, 'B': 0.01}, {'A': 0.20}))


class StandardizedFeaturesTests(unittest.TestCase):
    def test_worlddata_emits_risk_adjusted_and_breadth_features_without_lookahead(self):
        d0 = 20000
        closes = {
            'UPUSDT': make_linear_series(d0, 40, 100.0, 0.01),
            'DNUSDT': make_linear_series(d0, 40, 100.0, -0.01),
            'ZIGUSDT': make_zigzag_series(d0, 40, 100.0, 0.08),
        }
        qvol = {
            'UPUSDT': {d0 + i: (2e6 if i >= 28 else 1e6) for i in range(40)},
            'DNUSDT': {d0 + i: 1e6 for i in range(40)},
            'ZIGUSDT': {d0 + i: 1e6 for i in range(40)},
        }
        w = WorldData(closes, ['UPUSDT', 'DNUSDT', 'ZIGUSDT'], qvol=qvol)
        day = d0 + 34
        facts = w.facts(day, (day + 1) * 24)
        by = {(f['subject'], f['metric']): f['value'] for f in facts}

        self.assertGreater(float(by[('UPUSDT', 'eff14')]), 0.95)
        self.assertLess(float(by[('DNUSDT', 'eff14')]), -0.95)
        self.assertLess(abs(float(by[('ZIGUSDT', 'eff14')])), 0.2)
        self.assertEqual(by[('UPUSDT', 'cs_rank_ram7')], '1/3')
        self.assertGreater(float(by[('UPUSDT', 'qv_ratio')]), 1.5)
        self.assertIn(('UPUSDT', 'dd30_z'), by)
        self.assertIn(('MARKET', 'breadth_7d_pct'), by)
        self.assertIn(('MARKET', 'breadth_30d_pct'), by)
        self.assertIn(('MARKET', 'mkt_median_ret7d_pct'), by)
        self.assertIn(('MARKET', 'mkt_dispersion_7d_pct'), by)

        closes['UPUSDT'][day + 1] = '999999.0'
        facts2 = w.facts(day, (day + 1) * 24)
        self.assertEqual(facts, facts2)


class QuantCoreAndOverlayTests(unittest.IsolatedAsyncioTestCase):
    def _ctx(self, sym_feats, market_feats, *, positions=None, cash=1000.0, prices=None):
        ev = []
        pxs = dict(prices) if prices else {s: 100.0 for s in sym_feats}
        for s, fm in sym_feats.items():
            for m, v in fm.items():
                ev.append(dict(id=f'{m}:{s}:2026-01-01', subject=s, metric=m, value=str(v), available=2400))
        for m, v in market_feats.items():
            ev.append(dict(id=f'{m}:MARKET:2026-01-01', subject='MARKET', metric=m, value=str(v), available=2400))
        pos = positions or {}
        eq = cash + sum(q * pxs.get(s, 0.0) for s, q in pos.items())
        return dict(
            as_of=2400,
            mandate=dict(universe=sorted(sym_feats)),
            account=dict(cash=cash, positions=pos, prices=pxs, equity=eq, as_of=2400),
            evidence=ev,
        )

    async def test_quant_core_goes_all_cash_in_bear_market(self):
        ctx = self._ctx(
            {
                'A': dict(ret7d_closed=-0.05, ram7=-0.10, ram30=-0.20, eff14=-0.6, dd30_z=-2.5, vol30_pct=40.0, qv24_musd=500.0),
                'B': dict(ret7d_closed=-0.12, ram7=-0.20, ram30=-0.30, eff14=-0.7, dd30_z=-3.0, vol30_pct=60.0, qv24_musd=300.0),
            },
            dict(breadth_7d_pct=0.0, breadth_30d_pct=0.0),
            positions={'A': 5.0}, cash=500.0,
        )
        strat = QuantCoreStrategy()
        dec = await strat(ctx)
        self.assertEqual(dec.action, 'publish')
        self.assertEqual(dec.target, [])

    async def test_quant_core_prefers_smooth_uptrend_over_noisy_and_down(self):
        ctx = self._ctx(
            {
                'SMOOTH': dict(ret7d_closed=0.12, ram7=0.25, ram30=0.50, eff14=0.80, dd30_z=-0.3, vol30_pct=50.0, qv24_musd=10.0),
                'NOISY': dict(ret7d_closed=0.02, ram7=0.02, ram30=0.01, eff14=-0.05, dd30_z=-2.0, vol30_pct=120.0, qv24_musd=50.0),
                'DOWN_BIG': dict(ret7d_closed=-0.04, ram7=-0.10, ram30=-0.15, eff14=-0.50, dd30_z=-1.0, vol30_pct=35.0, qv24_musd=2000.0),
            },
            dict(breadth_7d_pct=66.7, breadth_30d_pct=66.7),
        )
        dec = await QuantCoreStrategy(top_k=2)(ctx)
        self.assertEqual(dec.action, 'publish')
        self.assertEqual([t.symbol for t in dec.target], ['SMOOTH'])

    async def test_strategy_overlay_injects_proposal_clamps_weights_and_enforces_no_trade(self):
        seen = []

        async def fake_ai(ctx):
            seen.append(ctx)
            return Decision('publish', '调仓', target=[Target('A', 0.38), Target('B', 0.02)],
                            why_better='A 和 B 均入选', rejudge_if='跌破趋势')

        ctx = self._ctx(
            {
                'A': dict(ret7d_closed=0.10, ram7=0.20, eff14=0.60, dd30_z=-0.5, vol30_pct=50.0),
                'B': dict(ret7d_closed=0.15, ram7=0.25, eff14=0.70, dd30_z=-0.2, vol30_pct=60.0),
            },
            dict(breadth_7d_pct=100.0, breadth_30d_pct=100.0),
        )
        overlay = StrategyOverlay(fake_ai, inject_quant_proposal=True, weight_mode='anchored_equal',
                                  weight_band=0.35, no_trade_zone=True)
        d1 = await overlay(ctx)
        self.assertIn('quant_proposal', seen[0])
        self.assertIn('thesis_ledger', seen[0])
        self.assertEqual(d1.action, 'publish')
        wmap = {t.symbol: t.weight for t in d1.target}
        self.assertAlmostEqual(sum(wmap.values()), 0.40, places=5)
        self.assertGreaterEqual(wmap['B'], 0.129)
        self.assertLessEqual(wmap['A'], 0.271)

        # 第二次唤醒：假设现仓已接近 [0.27, 0.13]，且 AI 再次提议相同权重 -> 命中死区转 wait
        ctx2 = self._ctx(
            {
                'A': dict(ret7d_closed=0.10, ram7=0.20, eff14=0.60, dd30_z=-0.5, vol30_pct=50.0),
                'B': dict(ret7d_closed=0.15, ram7=0.25, eff14=0.70, dd30_z=-0.2, vol30_pct=60.0),
            },
            dict(breadth_7d_pct=100.0, breadth_30d_pct=100.0),
            positions={'A': 2.65, 'B': 1.35}, cash=600.0,
        )
        d2 = await overlay(ctx2)
        self.assertEqual(d2.action, 'wait')
        self.assertEqual({x['symbol'] for x in seen[1]['thesis_ledger']}, {'A', 'B'})

    async def test_overlay_does_not_launder_negative_or_nan_weights_and_delays_thesis_entry_price(self):
        # B08 回归：非法负权重/NaN 必须原样交给引擎拒收，不被 overlay 洗白成合法权重
        async def bad_neg(ctx):
            return Decision('publish', 'bad', target=[Target('A', -0.2), Target('B', 0.5)], why_better='x')

        async def bad_nan(ctx):
            return Decision('publish', 'bad', target=[Target('A', float('nan'))], why_better='x')

        ctx = self._ctx(
            {'A': dict(ret7d_closed=0.10, ram7=0.20, eff14=0.60, dd30_z=-0.5, vol30_pct=50.0),
             'B': dict(ret7d_closed=0.10, ram7=0.20, eff14=0.60, dd30_z=-0.5, vol30_pct=50.0)},
            dict(breadth_7d_pct=100.0, breadth_30d_pct=100.0),
            prices={'A': 100.0, 'B': 100.0},
        )
        out_neg = await StrategyOverlay(bad_neg, weight_mode='anchored_equal')(ctx)
        self.assertEqual(out_neg.target[0].weight, -0.2)
        out_nan = await StrategyOverlay(bad_nan, weight_mode='anchored_equal')(ctx)
        self.assertTrue(math.isnan(out_nan.target[0].weight))

        # 论文账本应在持仓实际落地后绑定真实入场价（而非尚未成交的计划日价格）
        seen = []

        async def ok_ai(ctx):
            seen.append(ctx)
            return Decision('publish', 'entry', target=[Target('A', 0.4)], why_better='trend', rejudge_if='break')

        ov = StrategyOverlay(ok_ai, inject_quant_proposal=True, weight_mode='anchored_equal', no_trade_zone=False)
        await ov(ctx)  # 计划建仓，当日价格 100，尚未成交
        self.assertEqual(ov.thesis_ledger, {})  # 未成交前不污染正式台账
        # 假设次日成交落地，价格涨到 120 且实际持仓落地
        ctx_filled = self._ctx(
            {'A': dict(ret7d_closed=0.12, ram7=0.22, eff14=0.65, dd30_z=-0.2, vol30_pct=50.0)},
            dict(breadth_7d_pct=100.0, breadth_30d_pct=100.0),
            positions={'A': 3.33}, cash=600.0, prices={'A': 120.0},
        )
        await ov(ctx_filled)
        ledger = seen[1]['thesis_ledger']
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0]['symbol'], 'A')
        self.assertAlmostEqual(ledger[0]['entry_price'], 120.0)

    def test_quant_core_scale_invariant_hysteresis_and_vol_target(self):
        # 尺度不变滞回：同样 -6% 7日回调（30d为正、eff14健康），高波(200%)属于 -0.22σ 正常噪声应保留，低波(30%)属于 -1.44σ 破位应退出
        strat = QuantCoreStrategy(top_k=2, hold_buffer=2, use_regime_sizing=True, target_vol_pct=65.0)
        ctx = self._ctx(
            {
                'HI_VOL': dict(ret7d_closed=-0.06, ret30d_pct=25.0, ram7=-0.03, ram30=0.125, eff14=0.25, dd30_z=-1.2, vol30_pct=200.0, qv24_musd=100.0),
                'LO_VOL': dict(ret7d_closed=-0.06, ret30d_pct=5.0, ram7=-0.20, ram30=0.167, eff14=0.05, dd30_z=-2.5, vol30_pct=30.0, qv24_musd=100.0),
                'WEAK_BOUNCE': dict(ret7d_closed=0.02, ret30d_pct=-20.0, ram7=0.02, ram30=-0.20, eff14=0.04, dd30_z=-2.8, vol30_pct=100.0, qv24_musd=100.0),
            },
            dict(breadth_7d_pct=40.0, breadth_30d_pct=50.0),
            positions={'HI_VOL': 1.0, 'LO_VOL': 1.0}, cash=800.0,
            prices={'HI_VOL': 100.0, 'LO_VOL': 100.0, 'WEAK_BOUNCE': 100.0},
        )
        a = strat.analyze(ctx)
        self.assertIn('HI_VOL', a['selected'])
        self.assertNotIn('LO_VOL', a['selected'])
        # eff14=0.04 <= eff_entry_min(0.10) 的随机游走弱反弹不得新入选
        self.assertNotIn('WEAK_BOUNCE', a['selected'])
        # 高波(200%)单标的触发组合波动率目标上限，总仓位应收敛
        self.assertLessEqual(a['total_weight'], 0.35)
        # 显式股票 5x24 Profile 参数化验证（目标波动 20%）
        eq_strat = QuantCoreStrategy(profile='equity_5x24')
        self.assertEqual(eq_strat.profile.periods_per_year, 252)
        self.assertEqual(eq_strat.target_vol_pct, 20.0)

    def test_p0_nan_weight_max_single_cap_dead_coin_and_stale_price_guards(self):
        # P0: anchored_weights 遇 NaN 必须抛错，绝不洗白满仓
        with self.assertRaises(ValueError):
            anchored_weights(['A', 'B'], float('nan'))
        # P0: 牛市满额与 inv_vol 绝不击穿 max_single_weight
        strat = QuantCoreStrategy(top_k=2, weight_method='inv_vol', max_single_weight=0.20, target_vol_pct=None)
        ctx = self._ctx(
            {
                'A': dict(ret7d_closed=0.10, ram7=0.30, eff14=0.60, dd30_z=-0.2, vol30_pct=30.0, qv24_musd=100.0),
                'B': dict(ret7d_closed=0.12, ram7=0.25, eff14=0.55, dd30_z=-0.3, vol30_pct=150.0, qv24_musd=100.0),
                'DEAD': dict(ret7d_closed=0.90, ram7=2.00, eff14=0.95, dd30_z=0.0, vol30_pct=50.0, qv24_musd=0.0),
                'STALE': dict(ret7d_closed=0.80, ram7=1.80, eff14=0.90, dd30_z=0.0, vol30_pct=50.0, qv24_musd=100.0),
            },
            dict(breadth_7d_pct=100.0, breadth_30d_pct=100.0, mkt_avg_corr_30d=0.8),
            prices={'A': 100.0, 'B': 100.0, 'DEAD': 100.0, 'STALE': 100.0},
        )
        ctx['account']['stale_prices'] = ['STALE']
        a = strat.analyze(ctx)
        self.assertNotIn('DEAD', a['selected'])
        self.assertNotIn('STALE', a['selected'])
        self.assertNotIn('DEAD', [c['symbol'] for c in a['top_candidates']])
        self.assertTrue(all(w <= 0.20 + 1e-6 for w in a['weights'].values()))
        self.assertAlmostEqual(a['eff_corr'], 0.8, places=3)

    async def test_p0_zero_weight_pruning_no_trade_invalid_passthrough_and_native_zero_sanitize(self):
        ctx = self._ctx(
            {
                'A': dict(ret7d_closed=0.12, ret30d_pct=20.0, ram7=0.20, ram30=0.25, eff14=0.40, dd30_z=-0.5, vol30_pct=80.0, qv24_musd=100.0),
                'B': dict(ret7d_closed=-0.02, ret30d_pct=20.0, ram7=-0.02, ram30=0.20, eff14=0.25, dd30_z=-1.0, vol30_pct=100.0, qv24_musd=80.0),
            },
            dict(breadth_7d_pct=50.0, breadth_30d_pct=50.0),
            positions={'A': 5.0, 'B': 5.0}, cash=0.0, prices={'A': 100.0, 'B': 100.0},
        )
        # 1) P0: Target('B', 0.0) 显式清仓绝不被 anchored_equal 复活成重仓
        async def clear_b(c):
            return Decision('publish', 'clear B', target=[Target('A', 0.40), Target('B', 0.0)], why_better='exit B')

        ov1 = StrategyOverlay(clear_b, weight_mode='anchored_equal', weight_band=0.35)
        out1 = await ov1(ctx)
        self.assertEqual([t.symbol for t in out1.target], ['A'])
        self.assertAlmostEqual(out1.target[0].weight, 0.40, places=5)
        self.assertIn('zero_weight_pruned', ov1.audit_log[-1]['modifications'])

        # 2) P0: 非法超 1 杠杆 / 重复标的绝不被 no_trade_zone 洗白成 wait，也不污染 _pending_thesis
        async def over_lev(c):
            return Decision('publish', 'lev', target=[Target('A', 0.52), Target('B', 0.51)], why_better='x', rejudge_if='bad_rule')

        ov2 = StrategyOverlay(over_lev, no_trade_zone=True, weight_mode='anchored_equal')
        out2 = await ov2(ctx)
        self.assertEqual(out2.action, 'publish')
        self.assertAlmostEqual(sum(t.weight for t in out2.target), 1.03, places=4)
        self.assertEqual(ov2._pending_thesis, {})
        self.assertEqual(ov2.audit_log[-1]['modifications'], ['invalid_passthrough'])

        # 3) P1: Target('A', None) 不抛 TypeError
        async def none_w(c):
            return Decision('publish', 'none', target=[Target('A', None)], why_better='x')  # type: ignore[arg-type]

        out3 = await StrategyOverlay(none_w, no_trade_zone=True)(ctx)
        self.assertEqual(out3.action, 'publish')

        # 4) 决策 4 纯原生零清洗：超长 reason(>2000) 与漏填 why_better 保持原样交给引擎拒收
        async def verbose_raw(c):
            return Decision('publish', '长' * 2500, target=[Target('A', 0.3)], why_better='', evidence=['expired_id'])

        out4 = await StrategyOverlay(verbose_raw, sanitize_evidence=False)(ctx)
        self.assertEqual(len(out4.reason), 2500)
        self.assertEqual(out4.why_better, '')
        self.assertEqual(out4.evidence, ['expired_id'])

    async def test_hard_risk_event_budget_rolling_entry_price_and_minimal_snapshot_status(self):
        seen = []

        async def aggressive_ai(c):
            seen.append(c)
            # 试图买停牌/硬止损币 BAD(0.20) + 量化外事件币 EVT(0.30) + 量化核心币 CORE(0.20)
            return Decision('publish', 'event', target=[Target('BAD', 0.20), Target('EVT', 0.30), Target('CORE', 0.20)], why_better='ev')

        ctx = self._ctx(
            {
                'CORE': dict(ret7d_closed=0.15, ret30d_pct=25.0, ram7=0.30, ram30=0.40, eff14=0.50, dd30_z=-0.5, vol30_pct=60.0, qv24_musd=100.0),
                'EVT': dict(ret7d_closed=-0.05, ret30d_pct=-10.0, ram7=-0.10, ram30=-0.15, eff14=-0.20, dd30_z=-1.5, vol30_pct=60.0, qv24_musd=100.0),
                'BAD': dict(ret7d_closed=-0.25, ret30d_pct=-40.0, ram7=-0.50, ram30=-0.60, eff14=-0.60, dd30_z=-4.5, vol30_pct=80.0, qv24_musd=100.0),
            },
            dict(breadth_7d_pct=33.0, breadth_30d_pct=33.0),
            positions={'CORE': 1.0}, cash=900.0, prices={'CORE': 100.0, 'EVT': 100.0, 'BAD': 100.0},
        )
        ctx['memory'] = dict(day=1, fills_recent=[dict(day=1, symbol='CORE', side='buy', qty=1.0, price=100.0)])
        ov = StrategyOverlay(aggressive_ai, inject_quant_proposal=True, enforce_hard_risk=True, event_alpha_cap=0.10)
        out = await ov(ctx)
        tmap = {t.symbol: t.weight for t in out.target}
        # 硬止损币 BAD 必须被剔除，量化外事件币 EVT 严格压至 <= 0.10
        self.assertNotIn('BAD', tmap)
        self.assertLessEqual(tmap.get('EVT', 0.0), 0.10 + 1e-6)
        self.assertIn('hard_risk_filtered', ov.audit_log[-1]['modifications'])
        self.assertIn('event_alpha_clamped', ov.audit_log[-1]['modifications'])

        # 加仓滚动加权均价检验：原 1@100 + 新买 4@200 -> 均价 180.0（而非停在 100.0）
        ctx2 = self._ctx(
            {'CORE': dict(ret7d_closed=-0.45)},  # 极简快照缺 vol30_pct 但暴跌 -45%
            dict(breadth_7d_pct=0.0, breadth_30d_pct=0.0),
            positions={'CORE': 5.0}, cash=100.0, prices={'CORE': 200.0},
        )
        ctx2['memory'] = dict(day=2, fills_recent=[
            dict(day=1, symbol='CORE', side='buy', qty=1.0, price=100.0),
            dict(day=2, symbol='CORE', side='buy', qty=4.0, price=200.0),
        ])
        await ov(ctx2)
        led2 = seen[-1]['thesis_ledger'][0]
        self.assertAlmostEqual(led2['entry_price'], 180.0, places=4)
        # 极简快照暴跌 -45% 必须标为 trend_broken，绝不误报 trend_intact
        self.assertEqual(led2['hold_status'], 'trend_broken')

    async def test_strict_anon_zero_time_leak_market_ticket_and_5x24_calendar(self):
        import json
        import tempfile
        from pathlib import Path
        from zhiheng.contracts import Ticket
        from zhiheng.engine import ResearchEngine
        from zhiheng.ledger import Ledger
        from zhiheng.simworld import build_world, run_world
        from zhiheng.worlddata import WorldData

        # 1) 决策 6: engine._check 必须放行 disclosure 的 subject='MARKET' 宏观工单，但仍拦 market skill 的 MARKET
        log = Ledger()
        try:
            async def noop_r(t, r): return None
            async def noop_p(c): return Decision('wait', 'ok')
            eng = ResearchEngine(log, noop_p, {'market': noop_r, 'disclosure': noop_r})
            eng.open(universe=['A'], metric='ret7d_closed', sources=['world'])
            s = log.view()
            eng._check(Decision('work', 'check macro', add=[Ticket('m1', 'disclosure', 'MARKET', 'q', 'a')]), s)
            with self.assertRaises(ValueError):
                eng._check(Decision('work', 'bad', add=[Ticket('m2', 'market', 'MARKET', 'q', 'a')]), s)
        finally:
            log.close()

        # 2) 决策 1: 5x24 休市股票数据（跳过周末 d%7 in (5,6)）滑窗仍正常产出 eff14 / vol30_pct / mkt_avg_corr_30d
        eq_closes = {'AAA': {}, 'BBB': {}}
        eq_qvol = {'AAA': {}, 'BBB': {}}
        p_a, p_b = 100.0, 50.0
        for d in range(20000, 20080):
            if d % 7 in (5, 6):
                continue
            p_a *= 1.005 if (d % 3) else 0.997
            p_b *= 1.003 if (d % 2) else 0.998
            eq_closes['AAA'][d] = str(round(p_a, 4))
            eq_closes['BBB'][d] = str(round(p_b, 4))
            eq_qvol['AAA'][d] = 5e7
            eq_qvol['BBB'][d] = 4e7
        wd = WorldData(eq_closes, ['AAA', 'BBB'], qvol=eq_qvol, periods_per_year=252)
        last_trade_d = max(eq_closes['AAA'])
        fs = wd.facts(last_trade_d, (last_trade_d + 1) * 24)
        metrics = {f['metric'] for f in fs}
        self.assertTrue({'eff14', 'vol30_pct', 'ram7', 'dd30_z', 'mkt_avg_corr_30d'}.issubset(metrics))

        # 3) 决策 5: strict_anon=True 零时间泄露端到端（无公历年份/无 Unix 时间戳/ablation+audit 全通）
        d0 = 20376
        closes = {'BTCUSDT': {}, 'ETHUSDT': {}}
        for dd in range(d0 - 40, d0 + 10):
            closes['BTCUSDT'][dd] = str(round(50000.0 * (1.0 + 0.004 * (dd - d0 + 40)), 2))
            closes['ETHUSDT'][dd] = str(round(3000.0 * (1.0 + 0.002 * (dd - d0 + 40)), 2))
        world, meta, c_out, uni_out = build_world(closes, ['BTCUSDT', 'ETHUSDT'], scenario={'alias': True}, seed=7,
                                                  strict_anon=True, start_day=d0)
        seen_ctxs = []

        async def inspect_planner(c):
            seen_ctxs.append(c)
            syms = c['mandate']['universe']
            return Decision('publish', 'buy', target=[Target(syms[0], 0.3)], why_better='up',
                            evidence=[c['evidence'][0]['id']])

        with tempfile.TemporaryDirectory() as td:
            await run_world(c_out, d0, 3, scenario={'alias': True}, world=world, planner=inspect_planner,
                            timeout=30, log_dir=Path(td), worker=None)
            # 确认喂给 AI 的 JSON 中完全不含真实公历年份 2025 及真实 Unix 天数 20376 / 4890
            dump = json.dumps(seen_ctxs, ensure_ascii=False)
            self.assertNotIn('2025-', dump)
            self.assertNotIn('20376', dump)
            self.assertNotIn('1760', dump)
            self.assertEqual(seen_ctxs[0]['as_of'], 24)
            self.assertEqual(seen_ctxs[0]['memory']['day'], 1)
            ret7d_ids = [e['id'] for e in seen_ctxs[0]['evidence'] if e.get('metric') == 'ret7d_closed']
            self.assertTrue(ret7d_ids and all(x.endswith(':D001') for x in ret7d_ids))
            # 验证 ablation_report 与 decision_audit 在 strict_anon 虚拟时钟下完全兼容
            import importlib.util
            for mod_name in ('ablation_report', 'decision_audit'):
                sp = Path(__file__).resolve().parent.parent / 'scripts' / f'{mod_name}.py'
                spec = importlib.util.spec_from_file_location(mod_name, sp)
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                if mod_name == 'ablation_report':
                    rep = m.build_report(Path(td))
                    self.assertIn('weight_ability', rep)
                else:
                    rows = m.audit(Path(td))
                    self.assertTrue(len(rows) >= 1)

    async def test_p0_hard_risk_bucket_isolation_free_single_cap_and_wait_exit(self):
        # P0-1 & P1-1: --hard-risk 联用 anchored_equal / equal / anchored_inv_vol / max_names 绝不击穿 event_alpha_cap 与 max_single_weight
        # 同时验证右侧确认标的(RIGHT)与 rotate_out 老仓归入核心桶，仅左侧试探仓(EVT1/EVT2)锁进 <=10% 独立事件桶
        ctx = self._ctx(
            {
                'C1': dict(ret7d_closed=0.18, ret30d_pct=30.0, ram7=0.35, ram30=0.45, eff14=0.60, dd30_z=-0.3, vol30_pct=60.0, qv24_musd=100.0),
                'C2': dict(ret7d_closed=0.15, ret30d_pct=25.0, ram7=0.30, ram30=0.40, eff14=0.55, dd30_z=-0.4, vol30_pct=60.0, qv24_musd=100.0),
                'RIGHT': dict(ret7d_closed=0.12, ret30d_pct=20.0, ram7=0.25, ram30=0.30, eff14=0.40, dd30_z=-0.5, vol30_pct=60.0, qv24_musd=100.0),
                'ROT': dict(ret7d_closed=0.04, ret30d_pct=15.0, ram7=0.05, ram30=0.10, eff14=0.08, dd30_z=-0.8, vol30_pct=60.0, qv24_musd=100.0),
                'EVT1': dict(ret7d_closed=-0.05, ret30d_pct=-10.0, ram7=-0.10, ram30=-0.15, eff14=-0.20, dd30_z=-1.5, vol30_pct=25.0, qv24_musd=100.0),
                'EVT2': dict(ret7d_closed=-0.06, ret30d_pct=-12.0, ram7=-0.12, ram30=-0.18, eff14=-0.25, dd30_z=-1.6, vol30_pct=25.0, qv24_musd=100.0),
            },
            dict(breadth_7d_pct=66.7, breadth_30d_pct=66.7),
            positions={'ROT': 1.0}, cash=900.0,
            prices={'C1': 100.0, 'C2': 100.0, 'RIGHT': 100.0, 'ROT': 100.0, 'EVT1': 100.0, 'EVT2': 100.0},
        )
        qc = QuantCoreStrategy(top_k=2, hold_buffer=0, max_single_weight=0.25)
        a = qc.analyze(ctx)
        self.assertEqual(a['hold_statuses']['ROT'], 'rotate_out')
        self.assertIn('RIGHT', a['right_side_ok'])
        self.assertIn('ROT', a['right_side_ok'])
        self.assertNotIn('EVT1', a['right_side_ok'])

        async def multi_event_ai(c):
            return Decision(
                'publish', 'mix',
                target=[Target('C1', 0.25), Target('C2', 0.25), Target('EVT1', 0.15), Target('EVT2', 0.15)],
                why_better='ev',
            )

        for wm in ('anchored_equal', 'equal', 'anchored_inv_vol'):
            ov = StrategyOverlay(multi_event_ai, quant_core=qc, weight_mode=wm, weight_band=0.35,
                                 enforce_hard_risk=True, event_alpha_cap=0.10)
            out = await ov(ctx)
            tm = {t.symbol: t.weight for t in out.target}
            ev_sum = tm.get('EVT1', 0.0) + tm.get('EVT2', 0.0)
            self.assertLessEqual(ev_sum, 0.10 + 1e-5, f'{wm} breached event_alpha_cap: {tm}')
            self.assertGreater(ev_sum, 0.05, f'{wm} wrongly wiped event alpha: {tm}')
            self.assertTrue(all(w <= 0.25 + 1e-6 for w in tm.values()), f'{wm} breached single cap: {tm}')

        # P0-1b: weight_mode='free' 且 max_names=None 同样强制执行 max_single_weight=0.25 并记 single_weight_capped
        async def yolo_ai(c):
            return Decision('publish', 'yolo', target=[Target('C1', 0.80)], why_better='all in')

        ov_free = StrategyOverlay(yolo_ai, quant_core=qc, weight_mode='free', enforce_hard_risk=True)
        out_free = await ov_free(ctx)
        self.assertAlmostEqual(out_free.target[0].weight, 0.25, places=5)
        self.assertIn('single_weight_capped', ov_free.audit_log[-1]['modifications'])

        # P1-1: RIGHT 与 rotate_out 老仓不受 10% 事件桶限制
        async def right_and_rot_ai(c):
            return Decision('publish', 'keep rot and right',
                            target=[Target('RIGHT', 0.20), Target('ROT', 0.20)], why_better='valid')

        ov_rr = StrategyOverlay(right_and_rot_ai, quant_core=qc, weight_mode='anchored_equal',
                                enforce_hard_risk=True, event_alpha_cap=0.10)
        out_rr = await ov_rr(ctx)
        tm_rr = {t.symbol: t.weight for t in out_rr.target}
        self.assertGreater(tm_rr['RIGHT'], 0.15)
        self.assertGreater(tm_rr['ROT'], 0.15)
        self.assertNotIn('event_alpha_clamped', ov_rr.audit_log[-1]['modifications'])

        # P0-3: --hard-risk 穿透合法 wait，强制退出触发硬止损/死币的持仓
        ctx_bad = self._ctx(
            {
                'GOOD': dict(ret7d_closed=0.10, ram7=0.25, eff14=0.50, dd30_z=-0.5, vol30_pct=60.0, qv24_musd=100.0),
                'BAD': dict(ret7d_closed=-0.30, ram7=-0.60, eff14=-0.70, dd30_z=-4.5, vol30_pct=80.0, qv24_musd=0.0),
            },
            dict(breadth_7d_pct=50.0, breadth_30d_pct=50.0),
            positions={'GOOD': 2.0, 'BAD': 2.0}, cash=600.0,
            prices={'GOOD': 100.0, 'BAD': 100.0},
        )

        async def stubborn_wait(c):
            return Decision('wait', 'continue holding everything')

        ov_wait = StrategyOverlay(stubborn_wait, quant_core=qc, enforce_hard_risk=True)
        out_wait = await ov_wait(ctx_bad)
        self.assertEqual(out_wait.action, 'publish')
        self.assertEqual([t.symbol for t in out_wait.target], ['GOOD'])
        self.assertIn('hard_risk_forced_exit', ov_wait.audit_log[-1]['modifications'])

    async def test_p0_zero_sanitize_no_trade_zone_and_rejected_thesis_isolation(self):
        from zhiheng.contracts import Ticket
        ctx = self._ctx(
            {'A': dict(ret7d_closed=0.10, ram7=0.20, eff14=0.40, dd30_z=-0.5, vol30_pct=60.0, qv24_musd=100.0)},
            dict(breadth_7d_pct=100.0, breadth_30d_pct=100.0),
            positions={'A': 3.0}, cash=700.0, prices={'A': 100.0},
        )
        # P0-2: 非法 publish（超长 3000 字 / 假 evidence / 缺 why_better / 夹带工单）遇 no_trade_zone 绝不洗白成 wait，且不污染 _pending_thesis
        async def bad_publish(c):
            return Decision(
                'publish', 'X' * 3000, target=[Target('A', 0.30)],
                why_better='', evidence=['FAKE_ID'], rejudge_if='POISONED_RULE',
                add=[Ticket('k1', 'disclosure', 'A', 'q', 'a')],
            )

        ov = StrategyOverlay(bad_publish, no_trade_zone=True, sanitize_evidence=False)
        out = await ov(ctx)
        self.assertEqual(out.action, 'publish')
        self.assertEqual(len(out.reason), 3000)
        self.assertEqual(out.evidence, ['FAKE_ID'])
        self.assertEqual(ov._pending_thesis, {})
        self.assertEqual(ov.audit_log[-1]['modifications'], ['invalid_passthrough'])

        # P1-4: 全现金下 Target('A', 0.0) 且缺 why_better 绝不被 zero_weight_pruned 删成 [] 洗白
        ctx_cash = self._ctx(
            {'A': dict(ret7d_closed=0.10, ram7=0.20, eff14=0.40, dd30_z=-0.5, vol30_pct=60.0, qv24_musd=100.0)},
            dict(breadth_7d_pct=100.0, breadth_30d_pct=100.0),
            positions={}, cash=1000.0, prices={'A': 100.0},
        )

        async def bad_zero(c):
            return Decision('publish', 'zero', target=[Target('A', 0.0)], why_better='')

        ov_z = StrategyOverlay(bad_zero, inject_quant_proposal=True, sanitize_evidence=False)
        out_z = await ov_z(ctx_cash)
        self.assertEqual(len(out_z.target), 1)
        self.assertEqual(ov_z.audit_log[-1]['modifications'], ['invalid_passthrough'])

    async def test_p0_5x24_weekend_holiday_unheld_halt_corr_align_and_vol_floor(self):
        from zhiheng.simworld import run_world
        from zhiheng.worlddata import WorldData

        # 1) P0-5 & P1-2: 单日停牌下 mkt_avg_corr_30d 按日期交集对齐仍 >= 0.90；vol_floor_pct=5.0 贯通 WorldData 精确生效
        d0 = 20100
        c_corr = {'AAA': {}, 'BBB': {}}
        q_corr = {'AAA': {}, 'BBB': {}}
        pa, pb = 100.0, 100.0
        for d in range(d0 - 40, d0 + 1):
            mult = 1.002 if (d % 2 == 0) else 0.9985
            pa *= mult
            pb *= mult
            if d != d0 - 10:  # AAA 在 10 天前停牌 1 天
                c_corr['AAA'][d] = str(round(pa, 6))
                q_corr['AAA'][d] = 5e7
            c_corr['BBB'][d] = str(round(pb, 6))
            q_corr['BBB'][d] = 5e7
        wd = WorldData(c_corr, ['AAA', 'BBB'], qvol=q_corr, periods_per_year=252, vol_floor_pct=5.0)
        fmap = {(f['subject'], f['metric']): float(f['value']) for f in wd.facts(d0, (d0 + 1) * 24)
                if f['metric'] in ('mkt_avg_corr_30d', 'vol30_pct', 'ram7', 'dd30_z')}
        self.assertGreaterEqual(fmap[('MARKET', 'mkt_avg_corr_30d')], 0.90)
        # 低波股票 vol30_pct < 5%，denom_vol=5.0 而非硬编码 10.0
        self.assertLess(fmap[('BBB', 'vol30_pct')], 5.0)
        r7_bbb = (float(c_corr['BBB'][d0]) / float(c_corr['BBB'][d0 - 7]) - 1.0) * 100.0
        self.assertAlmostEqual(fmap[('BBB', 'ram7')], round(r7_bbb / 5.0, 3), places=3)

        # 2) P0-4: 5x24 跨周末 + 3 天长假运行 run_world 绝不触发周末清仓，且周末起跑不崩溃
        eq_c = {'EQA': {}, 'EQB': {}}
        eq_q = {'EQA': {}, 'EQB': {}}
        qa, qb = 100.0, 100.0
        # 2025-01-01 为周三；构造 60 自然日仅工作日有行情（再挖掉一个周一模拟 3 天长假）
        start_base = 20050
        for d in range(start_base - 45, start_base + 20):
            if d % 7 in (5, 6) or d == start_base + 7:
                continue
            qa *= 1.006
            qb *= 1.003
            eq_c['EQA'][d] = str(round(qa, 4))
            eq_c['EQB'][d] = str(round(qb, 4))
            eq_q['EQA'][d] = 5e7
            eq_q['EQB'][d] = 5e7
        wd_eq = WorldData(eq_c, ['EQA', 'EQB'], qvol=eq_q, periods_per_year=252, vol_floor_pct=5.0)
        strat_eq = QuantCoreStrategy(profile='equity_5x24', top_k=2, max_single_weight=0.25)
        # 周末休市日起跑不崩溃且跨周末/长假后维持持仓、不出现周末清仓单
        weekend_start = next(d for d in range(start_base, start_base + 7) if d % 7 == 5)
        res_eq = await run_world(eq_c, weekend_start, 14, world=wd_eq, planner=strat_eq, timeout=30)
        self.assertTrue(len(res_eq['daily']) >= 7)
        sells_eq = [f for f in res_eq['fills'] if f['side'] == 'sell']
        self.assertEqual(sells_eq, [], f'5x24 跨周末/长假出现意外清仓: {sells_eq}')

        # 3) P0-4b: 7x24 未持仓停牌币必须进 stale_prices，禁止 QuantCoreStrategy 买入
        halt_c = {'LIVE': {}, 'HALT': {}}
        halt_q = {'LIVE': {}, 'HALT': {}}
        for d in range(d0 - 40, d0 + 4):
            halt_c['LIVE'][d] = str(round(100.0 * (1.005 ** (d - (d0 - 40))), 4))
            halt_q['LIVE'][d] = 5e7
            if d != d0 + 1:  # HALT 在 d0+1 停牌且此前未持仓
                halt_c['HALT'][d] = str(round(100.0 * (1.012 ** (d - (d0 - 40))), 4))
                halt_q['HALT'][d] = 5e7
        wd_h = WorldData(halt_c, ['LIVE', 'HALT'], qvol=halt_q)
        seen_halt_days = []

        async def probe_halt(c):
            seen_halt_days.append((c['account']['stale_prices'], await QuantCoreStrategy(top_k=1)(c)))
            return seen_halt_days[-1][1]

        await run_world(halt_c, d0, 3, world=wd_h, planner=probe_halt, timeout=30)
        # d0+1（索引 1）HALT 未持仓停牌：必须出现在 stale_prices 且不被选中买入
        self.assertIn('HALT', seen_halt_days[1][0])
        self.assertNotIn('HALT', [t.symbol for t in (seen_halt_days[1][1].target or [])])

    async def test_p0_strict_anon_text_mask_auto_alias_market_worker_and_eval_parity(self):
        import importlib.util
        import json
        import tempfile
        from pathlib import Path
        from zhiheng.contracts import Ticket
        from zhiheng.simworld import build_world, run_world
        from zhiheng.worlddata import WorldData

        # 1) P0-6 & P1-3: strict_anon=True 即使未设 scenario['alias'] 也自动匿名 + 脱敏年份/月日/高价/Sui + 提币宏观双挂 MARKET
        d0 = 20376
        closes = {'BTCUSDT': {}, 'SUIUSDT': {}}
        for dd in range(d0 - 40, d0 + 5):
            closes['BTCUSDT'][dd] = str(round(95000.0 * (1.003 ** (dd - (d0 - 40))), 2))
            closes['SUIUSDT'][dd] = str(round(2.5 * (1.002 ** (dd - (d0 - 40))), 4))
        w, meta, c_out, uni_out = build_world(closes, ['BTCUSDT', 'SUIUSDT'], scenario={}, seed=7,
                                              strict_anon=True, start_day=d0)
        self.assertTrue(meta['strict_anon'])
        self.assertIsNotNone(meta['alias'])
        # 注入含年份/月日/高价/Sui/宏观词的真实形态新闻，验证脱敏与双挂 MARKET
        from zhiheng.interventions import anonymize, sanitize_strict_texts
        _, n_anon, _, _, mp = anonymize(
            closes,
            [dict(date='2025-10-15', title='Fed warns Bitcoin and Sui after October 10 2025 drop from $110,000 on Coinbase', link='https://x.com/btc')],
            ['BTCUSDT', 'SUIUSDT'], seed=7,
        )
        n_clean, _ = sanitize_strict_texts(n_anon)
        t_clean = n_clean[0]['title']
        for leaked in ('2025', 'October 10', '$110,000', 'Bitcoin', 'Sui', 'Coinbase'):
            self.assertNotIn(leaked, t_clean, f'strict_anon leaked {leaked!r} in {t_clean!r}')
        # 验证同时提及币名和 Fed 的新闻在 WorldData 中同样产出 subject='MARKET', metric='macro_news'
        wd_m = WorldData(c_out, uni_out, news_rows=n_clean, strict_anon=True, start_day=d0, aliased=True)
        m_facts = wd_m.facts(d0, 24)
        self.assertTrue(any(f['subject'] == 'MARKET' and f['metric'] == 'macro_news' for f in m_facts))

        # 2) P1-3 & P1-4: 端到端验证 subject='MARKET' worker 可通过 get_macro() 看到 breadth_7d_pct 且 WORLD.day == MEMORY.day
        macro_tool_outputs = []

        def fake_worker(tools):
            tmap = {fn.__name__: fn for fn in tools}

            class _FakeAgent:
                async def run(self, msg):
                    macro_tool_outputs.append(json.loads(tmap['get_macro']()))
                    class _Res:
                        output = dict(answer='macro ok', confidence='高', findings=['f1', 'f2'], evidence=[], caveats='')
                    return _Res()

            return _FakeAgent()

        called_work = {'done': False}
        world_mem_days = []

        async def worker_planner(c):
            world_mem_days.append((c['world']['day'], c['memory']['day']))
            if not called_work['done']:
                called_work['done'] = True
                return Decision('work', 'check macro', add=[Ticket('D001_mkt', 'disclosure', 'MARKET', 'check breadth', 'ok')])
            return Decision('wait', 'done')

        await run_world(c_out, d0, 1, world=wd_m, planner=worker_planner, worker=fake_worker, timeout=30)
        self.assertEqual(world_mem_days[0], (1, 1))
        self.assertTrue(macro_tool_outputs and any(x['metric'] == 'breadth_7d_pct' for x in macro_tool_outputs[0]['latest']))

        # 3) P0-7 & P0-8: 停牌日 ablation_report 与 run_world 净值严格对齐(<0.05) + run_rule_baselines 命中 sim_day + bench 纯 OOS 判交
        hc = {'A': {}, 'B': {}}
        for dd in range(d0 - 15, d0 + 6):
            hc['B'][dd] = '100.0'
            if dd == d0 + 2:
                continue  # A 在 d0+2 停牌，d0+3 复牌暴涨至 150
            hc['A'][dd] = '150.0' if dd >= d0 + 3 else '100.0'
        w_h, _, hc_out, hu_out = build_world(hc, ['A', 'B'], scenario={}, seed=9, strict_anon=True, start_day=d0)
        sym_a = hu_out[0] if w_h.closes[hu_out[0]][d0 + 3] != w_h.closes[hu_out[0]][d0] else hu_out[1]

        async def halt_trade_planner(c):
            rel = c['memory']['day']
            if rel == 1:
                return Decision('publish', 'buy A', target=[Target(sym_a, 0.8)], why_better='buy')
            if rel == 2:
                return Decision('publish', 'sell A on halt next day', target=[], why_better='exit')
            return Decision('wait', 'hold')

        with tempfile.TemporaryDirectory() as td:
            res_h = await run_world(hc_out, d0, 5, world=w_h, planner=halt_trade_planner, timeout=30, log_dir=Path(td))
            scripts_dir = Path(__file__).resolve().parent.parent / 'scripts'
            for name in ('ablation_report', 'run_rule_baselines', 'run_regime_bench'):
                spec = importlib.util.spec_from_file_location(name, scripts_dir / f'{name}.py')
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if name == 'ablation_report':
                    rep = mod.build_report(Path(td))
                    self.assertLess(abs(rep['portfolios']['ai']['final'] - res_h['summary']['final_equity']), 0.05)
                elif name == 'run_rule_baselines':
                    expo = mod.load_ai_exposure(Path(td) / 'decisions.jsonl')
                    self.assertIn(d0, expo)
                    self.assertAlmostEqual(expo[d0], 0.8, places=4)
                else:
                    # --days 30 下，与 R1 [20243,20303) / R2 [20376,20436) 局部相交窗口必须全部剔除
                    self.assertFalse(mod._is_pure_oos_window(20298, 30))
                    self.assertFalse(mod._is_pure_oos_window(20418, 30))
                    self.assertTrue(mod._is_pure_oos_window(20303, 30))


if __name__ == '__main__':
    unittest.main()
