# -*- coding: utf-8 -*-
"""
期货期限结构课程作业：可复现一键版（主案例：SHFE 沪铜 CU）
功能：
1. 下载期货日行情（AKShare）
2. 清洗并筛选指定品种（默认 CU）
3. 构建最近交易日 + 历史若干日期的期限结构
4. 判定升水/贴水（绝对价差、百分比价差、回归斜率）
5. 输出图表、结果表、简易策略回测结果

运行：
    pip install -r requirements.txt
    python main.py
"""

from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 中文显示
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC", "Arial Unicode MS"]

try:
    import akshare as ak
except ImportError as e:
    raise SystemExit("请先安装 akshare：pip install akshare") from e


@dataclass
class ProjectConfig:
    market: str = "SHFE"      # SHFE for CU; CFFEX for IF
    variety: str = "CU"       # CU or IF
    start_date: str = "20250101"
    end_date: str = "20260325"
    price_field: str = "close"
    min_volume: float = 1.0
    n_hist_dates: int = 3
    out_dir: str = "outputs"
    strategy_lookback: int = 60


def fetch_futures_daily(market: str, start_date: str, end_date: str) -> pd.DataFrame:
    return ak.get_futures_daily(start_date=start_date, end_date=end_date, market=market)


def clean_daily_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"].astype(str), errors="coerce")
    for col in ["open", "high", "low", "close", "settle", "pre_settle",
                "turnover", "volume", "open_interest"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["symbol"] = out["symbol"].astype(str).str.strip()
    out["variety"] = out["variety"].astype(str).str.strip()
    out["symbol_std"] = out["symbol"].str.upper()
    out["variety_std"] = out["variety"].str.upper()
    out = out.dropna(subset=["date", "symbol_std"])
    out = out.sort_values(["date", "symbol_std"]).reset_index(drop=True)
    return out


def _extract_yyyymm(symbol_std: str) -> Optional[Tuple[int, int]]:
    m = re.search(r"(\d{4})$", symbol_std)
    if not m:
        return None
    yy, mm = int(m.group(1)[:2]), int(m.group(1)[2:])
    year = 2000 + yy
    if not (1 <= mm <= 12):
        return None
    return year, mm


def third_friday(year: int, month: int) -> pd.Timestamp:
    first = pd.Timestamp(year, month, 1)
    offset = (4 - first.weekday()) % 7
    first_friday = first + pd.Timedelta(days=offset)
    return first_friday + pd.Timedelta(days=14)


def expiry_rule_fallback(symbol_std: str, market: str, variety_std: str) -> Optional[pd.Timestamp]:
    ym = _extract_yyyymm(symbol_std)
    if ym is None:
        return None
    y, m = ym

    if market.upper() == "CFFEX" and variety_std in {"IF", "IH", "IC", "IM"}:
        return third_friday(y, m)
    if market.upper() == "SHFE" and variety_std == "CU":
        return pd.Timestamp(y, m, 15)
    return pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)


def fetch_contract_expiry_map(market: str, trade_date: pd.Timestamp) -> Dict[str, pd.Timestamp]:
    dt_str = pd.Timestamp(trade_date).strftime("%Y%m%d")
    mapping: Dict[str, pd.Timestamp] = {}
    try:
        if market.upper() == "SHFE":
            info = ak.futures_contract_info_shfe(date=dt_str)
            if "合约代码" in info.columns and "到期日" in info.columns:
                tmp = info[["合约代码", "到期日"]].copy()
                tmp["symbol_std"] = tmp["合约代码"].astype(str).str.upper().str.strip()
                tmp["expiry"] = pd.to_datetime(tmp["到期日"], errors="coerce")
                tmp = tmp.dropna(subset=["symbol_std", "expiry"])
                mapping = dict(zip(tmp["symbol_std"], tmp["expiry"]))
        elif market.upper() == "CFFEX":
            info = ak.futures_contract_info_cffex(date=dt_str)
            if "合约代码" in info.columns and "最后交易日" in info.columns:
                tmp = info[["合约代码", "最后交易日"]].copy()
                tmp["symbol_std"] = tmp["合约代码"].astype(str).str.upper().str.strip()
                tmp["expiry"] = pd.to_datetime(tmp["最后交易日"], errors="coerce")
                tmp = tmp.dropna(subset=["symbol_std", "expiry"])
                mapping = dict(zip(tmp["symbol_std"], tmp["expiry"]))
    except Exception as e:
        print(f"[WARN] 合约到期信息获取失败：{market} {dt_str} -> {e}")
    return mapping


def pick_reference_dates(df: pd.DataFrame, variety_std: str, n_hist: int) -> List[pd.Timestamp]:
    dd = df[df["variety_std"] == variety_std]["date"].dropna().sort_values().unique()
    dd = pd.to_datetime(dd)
    if len(dd) == 0:
        return []
    last = dd[-1]
    if len(dd) <= n_hist + 1:
        hist = list(dd[:-1])
    else:
        idx = np.linspace(0, len(dd) - 2, n_hist, dtype=int)
        hist = [dd[i] for i in idx]
    return [last] + hist


def build_term_structure(df: pd.DataFrame, asof: pd.Timestamp, cfg: ProjectConfig,
                         expiry_map: Optional[Dict[str, pd.Timestamp]] = None) -> pd.DataFrame:
    asof = pd.Timestamp(asof).normalize()
    sub = df[(df["date"] == asof) & (df["variety_std"] == cfg.variety)].copy()
    if sub.empty:
        return sub

    if "volume" in sub.columns:
        sub = sub[sub["volume"].fillna(0) >= cfg.min_volume]

    if cfg.price_field not in sub.columns:
        raise ValueError(f"价格字段不存在：{cfg.price_field}")
    sub = sub.dropna(subset=[cfg.price_field, "symbol_std"])

    expiry_map = expiry_map or {}

    def get_expiry(sym: str) -> Optional[pd.Timestamp]:
        if sym in expiry_map:
            return expiry_map[sym]
        return expiry_rule_fallback(sym, cfg.market, cfg.variety)

    sub["expiry"] = pd.to_datetime(sub["symbol_std"].apply(get_expiry), errors="coerce")
    sub = sub.dropna(subset=["expiry"])
    sub["ttm_days"] = (sub["expiry"] - sub["date"]).dt.days
    sub = sub[sub["ttm_days"] > 0]

    out = sub[["date", "symbol_std", "expiry", "ttm_days", cfg.price_field,
               "volume", "open_interest"]].copy()
    out = out.rename(columns={"symbol_std": "symbol", cfg.price_field: "price"})
    out = out.sort_values("ttm_days").reset_index(drop=True)
    return out


def plot_term_structures(ts_list: List[pd.DataFrame], title: str, out_png: str) -> None:
    plt.figure(figsize=(12, 6))
    for ts in ts_list:
        if ts is None or ts.empty:
            continue
        label = pd.to_datetime(ts["date"].iloc[0]).strftime("%Y-%m-%d")
        plt.plot(ts["ttm_days"], ts["price"], marker="o", linewidth=1.8, label=label)
    plt.title(title)
    plt.xlabel("到期剩余时间 TTM（天）")
    plt.ylabel("价格")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def classify_curve_two_point(curve: pd.DataFrame, abs_th: float = 0.0, pct_th: float = 0.0) -> dict:
    curve = curve.sort_values("ttm_days").reset_index(drop=True)
    if curve.shape[0] < 2:
        return {"near": None, "far": None, "spread": np.nan, "pct": np.nan,
                "label_abs": None, "label_pct": None}
    near = curve.iloc[0]
    far = curve.iloc[-1]
    spread = float(far["price"] - near["price"])
    pct = float(far["price"] / near["price"] - 1.0)

    def label(x: float, th: float) -> Optional[str]:
        if np.isnan(x):
            return None
        if x > th:
            return "升水(contango)"
        if x < -th:
            return "贴水(backwardation)"
        return "近似平坦(flat)"

    return {
        "near": near["symbol"],
        "far": far["symbol"],
        "spread": spread,
        "pct": pct,
        "label_abs": label(spread, abs_th),
        "label_pct": label(pct, pct_th),
    }


def classify_curve_regression(curve: pd.DataFrame) -> dict:
    curve = curve.sort_values("ttm_days").reset_index(drop=True)
    if curve.shape[0] < 3:
        return {"beta": np.nan, "t": np.nan, "label_reg": None}
    x = curve["ttm_days"].astype(float).values / 365.0
    y = np.log(curve["price"].astype(float).values)
    try:
        import statsmodels.api as sm
        X = sm.add_constant(x)
        res = sm.OLS(y, X, missing="drop").fit()
        beta = float(res.params[1])
        t = float(res.tvalues[1])
    except Exception:
        beta = float(np.polyfit(x, y, deg=1)[0])
        t = np.nan

    if np.isnan(beta):
        label = None
    elif beta > 0:
        label = "升水(contango)"
    elif beta < 0:
        label = "贴水(backwardation)"
    else:
        label = "近似平坦(flat)"
    return {"beta": beta, "t": t, "label_reg": label}


def sharpe_ratio(daily_ret: pd.Series, rf_daily: float = 0.0) -> float:
    x = daily_ret.dropna() - rf_daily
    if len(x) < 30 or x.std(ddof=1) == 0:
        return np.nan
    return float((x.mean() / x.std(ddof=1)) * np.sqrt(252))


def max_drawdown(equity: pd.Series) -> float:
    eq = equity.dropna()
    if eq.empty:
        return np.nan
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return float(dd.min())


def backtest_spread_mean_reversion(spread: pd.Series, lookback: int = 60,
                                   entry_z: float = 1.2, exit_z: float = 0.2,
                                   fee: float = 0.0) -> tuple[pd.DataFrame, dict]:
    s = spread.dropna().copy()
    mu = s.rolling(lookback).mean()
    sd = s.rolling(lookback).std(ddof=1)
    z = (s - mu) / sd

    pos = pd.Series(0.0, index=s.index)
    cur = 0.0
    for t in s.index:
        if np.isnan(z.loc[t]):
            pos.loc[t] = cur
            continue
        if cur == 0:
            if z.loc[t] > entry_z:
                cur = -1.0
            elif z.loc[t] < -entry_z:
                cur = 1.0
        else:
            if abs(z.loc[t]) < exit_z:
                cur = 0.0
        pos.loc[t] = cur

    pnl = pos.shift(1).fillna(0.0) * s.diff()
    turnover = (pos.diff().abs() > 0).astype(float)
    pnl_net = pnl - turnover * fee
    notional = s.abs().rolling(lookback).mean().replace(0, np.nan)
    ret = (pnl_net / notional).fillna(0.0)
    equity = (1.0 + ret).cumprod()

    out = pd.DataFrame({"spread": s, "z": z, "position": pos,
                        "pnl": pnl_net, "ret": ret, "equity": equity})
    stats = {
        "样本天数": int(len(out)),
        "年化收益(粗略)": float(equity.iloc[-1] ** (252 / len(equity)) - 1.0) if len(equity) > 50 else np.nan,
        "夏普": sharpe_ratio(ret),
        "最大回撤": max_drawdown(equity),
        "换仓次数": int(turnover.sum()),
    }
    return out, stats


def make_daily_near_far_series(df: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """按日取近月与次近月，构造 spread/carry 序列，供简单策略演示。"""
    results = []
    for d, g in df[df["variety_std"] == cfg.variety].groupby("date"):
        exp_map = fetch_contract_expiry_map(cfg.market, d)
        curve = build_term_structure(df, d, cfg, exp_map)
        if curve.shape[0] < 2:
            continue
        near = curve.iloc[0]
        nxt = curve.iloc[1]
        spread = near["price"] - nxt["price"]
        carry = spread / near["price"] if near["price"] != 0 else np.nan
        results.append({
            "date": d,
            "near_symbol": near["symbol"],
            "next_symbol": nxt["symbol"],
            "near_price": near["price"],
            "next_price": nxt["price"],
            "spread": spread,
            "carry": carry,
        })
    return pd.DataFrame(results).sort_values("date").set_index("date")


def run_one(cfg: ProjectConfig) -> None:
    os.makedirs(cfg.out_dir, exist_ok=True)

    raw = fetch_futures_daily(cfg.market, cfg.start_date, cfg.end_date)
    df = clean_daily_df(raw)

    variety_df = df[df["variety_std"] == cfg.variety].copy()
    if variety_df.empty:
        raise ValueError(f"没有找到品种 {cfg.variety} 的数据。")

    data_path = os.path.join(cfg.out_dir, f"daily_{cfg.market}_{cfg.variety}.csv")
    variety_df.to_csv(data_path, index=False, encoding="utf-8-sig")
    print(f"[OK] 已保存：{data_path}")

    ref_dates = pick_reference_dates(variety_df, cfg.variety, cfg.n_hist_dates)
    if not ref_dates:
        raise ValueError("没有可用交易日。")

    ts_list = []
    panel_rows = []
    curve_rows = []

    for d in ref_dates:
        expiry_map = fetch_contract_expiry_map(cfg.market, d)
        ts = build_term_structure(df, d, cfg, expiry_map=expiry_map)
        ts_list.append(ts)
        if ts.empty:
            continue

        near_price = ts["price"].iloc[0]
        ts["spread_to_near"] = ts["price"] - near_price
        ts["pct_to_near"] = ts["price"] / near_price - 1.0
        ts["market"] = cfg.market
        ts["variety"] = cfg.variety
        panel_rows.append(ts)

        cls2 = classify_curve_two_point(ts)
        clsr = classify_curve_regression(ts)
        curve_rows.append({
            "date": d,
            "n_contracts": len(ts),
            "near_symbol": cls2["near"],
            "far_symbol": cls2["far"],
            "spread_far_near": cls2["spread"],
            "pct_far_near": cls2["pct"],
            "label_abs": cls2["label_abs"],
            "label_pct": cls2["label_pct"],
            "beta_logprice_per_year": clsr["beta"],
            "t_beta": clsr["t"],
            "label_reg": clsr["label_reg"],
        })

    panel = pd.concat(panel_rows, ignore_index=True)
    panel_path = os.path.join(cfg.out_dir, f"term_structure_panel_{cfg.market}_{cfg.variety}.csv")
    panel.to_csv(panel_path, index=False, encoding="utf-8-sig")
    print(f"[OK] 已保存：{panel_path}")

    curve_level = pd.DataFrame(curve_rows).sort_values("date")
    cls_dir = os.path.join(cfg.out_dir, f"classification_{cfg.market}_{cfg.variety}")
    os.makedirs(cls_dir, exist_ok=True)
    curve_path = os.path.join(cls_dir, "curve_level.csv")
    contract_path = os.path.join(cls_dir, "contract_level.csv")
    curve_level.to_csv(curve_path, index=False, encoding="utf-8-sig")
    panel.to_csv(contract_path, index=False, encoding="utf-8-sig")
    print(f"[OK] 已保存：{curve_path}")
    print(f"[OK] 已保存：{contract_path}")

    fig_path = os.path.join(cfg.out_dir, f"term_structure_{cfg.market}_{cfg.variety}.png")
    title = f"{cfg.market}-{cfg.variety} 期限结构（最近交易日 + 历史对比）"
    plot_term_structures(ts_list, title=title, out_png=fig_path)
    print(f"[OK] 已保存：{fig_path}")

    # 简单策略演示
    pair_df = make_daily_near_far_series(df, cfg)
    if len(pair_df) >= cfg.strategy_lookback + 10:
        bt_df, bt_stats = backtest_spread_mean_reversion(pair_df["spread"], lookback=cfg.strategy_lookback)
        bt_path = os.path.join(cfg.out_dir, f"backtest_spread_{cfg.market}_{cfg.variety}.csv")
        bt_df.to_csv(bt_path, encoding="utf-8-sig")
        pd.DataFrame([bt_stats]).to_csv(
            os.path.join(cfg.out_dir, f"backtest_summary_{cfg.market}_{cfg.variety}.csv"),
            index=False, encoding="utf-8-sig"
        )
        print(f"[OK] 已保存：{bt_path}")
    else:
        print("[WARN] 可用于策略演示的数据长度不足，跳过回测部分。")


if __name__ == "__main__":
    cfg = ProjectConfig(
        market="SHFE",
        variety="CU",
        start_date="20250101",
        end_date="20260325",
        price_field="close",
        min_volume=1.0,
        n_hist_dates=3,
        out_dir="outputs",
    )
    run_one(cfg)

    # 如果你想扩展到股指期货 IF，可取消下面注释：
    # if_cfg = ProjectConfig(market="CFFEX", variety="IF", start_date="20250101", end_date="20260325")
    # run_one(if_cfg)
