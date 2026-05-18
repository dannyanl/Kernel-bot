#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════╗
║       KC + RSI  ·  MT5 TRADING BOT  ·  MetaAPI Cloud Edition     ║
║                                                                   ║
║  Ejecutar:  python trading_bot.py                                 ║
║  Requiere:  pip install flask flask-cors pandas numpy requests    ║
║  Deploy:    Railway · Render · Fly.io · cualquier Linux           ║
╚═══════════════════════════════════════════════════════════════════╝
"""

import os, threading, time, json, logging, sys
from datetime import datetime, timedelta, timezone
from flask import Flask, jsonify, request, Response
from flask_cors import CORS
import pandas as pd
import numpy as np
import requests as http

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("KC_BOT")

# ════════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN
# ════════════════════════════════════════════════════════════════════
CFG = dict(
    token="",        # MetaAPI token   →  app.metaapi.cloud › API Tokens
    account_id="",   # MetaAPI Account ID (panel de MetaAPI)
    symbol="EURUSD", timeframe="M1",
    lot=0.01, sl_pips=14, tp_pips=24,
    max_open=1, magic=202601,
    kc_period=20, kc_atr_mult=2.0, atr_period=10,
    rsi_period=14, rsi_mid=50,
    poll_secs=8,
)

TF_MAP = {
    "M1":"1m","M2":"2m","M3":"3m","M4":"4m","M5":"5m","M6":"6m",
    "M10":"10m","M12":"12m","M15":"15m","M20":"20m","M30":"30m",
    "H1":"1h","H2":"2h","H3":"3h","H4":"4h","H6":"6h",
    "H8":"8h","H12":"12h","D1":"1d","W1":"1w","MN1":"1mn",
}

# ════════════════════════════════════════════════════════════════════
#  ESTADO GLOBAL
# ════════════════════════════════════════════════════════════════════
STATE = dict(
    connected=False, bot_running=False,
    account={}, positions=[], orders=[],
    history=[], signal=None, checklist=[],
    candles=[], error="", log=[],
    trades_today=0, wins=0, losses=0,
    backtest=None, bt_running=False,
    last_tick={}, equity_hist=[],
)
_lock = threading.Lock()

def s_log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    color = {"INFO":"cyan","WARN":"yellow","ERROR":"red","OK":"green"}.get(level,"cyan")
    with _lock:
        STATE["log"].insert(0, {"t":ts,"msg":msg,"c":color})
        if len(STATE["log"]) > 200:
            STATE["log"].pop()
    method = "warning" if level=="WARN" else ("error" if level=="ERROR" else "info")
    getattr(log, method)(msg)

# ════════════════════════════════════════════════════════════════════
#  METAAPI CLIENT
# ════════════════════════════════════════════════════════════════════
class MetaAPIClient:
    MANAGER_URL = "https://mt-manager-v1.agiliumtrade.agiliumtrade.ai"

    def __init__(self):
        self.token      = ""
        self.account_id = ""
        self.region     = "vint-hill"
        self._base      = ""
        self._headers   = {}

    def setup(self, token: str, account_id: str) -> dict:
        """Inicializa el cliente y detecta la región. Retorna {ok, error/account}."""
        self.token      = token
        self.account_id = account_id
        self._headers   = {
            "auth-token": token,
            "Content-Type": "application/json",
        }
        # Detectar región de la cuenta
        try:
            r = http.get(
                f"{self.MANAGER_URL}/users/current/accounts/{account_id}",
                headers=self._headers, timeout=15
            )
            if r.status_code == 401:
                return {"ok": False, "error": "Token inválido (401). Revisa tu MetaAPI token."}
            if r.status_code == 404:
                return {"ok": False, "error": "Account ID no encontrado (404). Revisa el ID de cuenta."}
            r.raise_for_status()
            data = r.json()
            self.region = data.get("region", "vint-hill")
            s_log(f"Región detectada: {self.region}", "INFO")
        except http.exceptions.ConnectionError:
            return {"ok": False, "error": "Sin conexión a internet o MetaAPI caído."}
        except http.exceptions.Timeout:
            return {"ok": False, "error": "Timeout conectando a MetaAPI (>15s)."}
        except Exception as e:
            s_log(f"Advertencia en detección de región: {e}", "WARN")
            # Continuar con región por defecto

        self._base = (
            f"https://mt-client-api-v1.{self.region}.agiliumtrade.ai"
            f"/users/current/accounts/{account_id}"
        )

        # Verificar acceso a la cuenta
        try:
            r2 = http.get(
                f"{self._base}/account-information",
                headers=self._headers, timeout=20
            )
            if r2.status_code in (401, 403):
                return {"ok": False, "error": "Sin permisos para acceder a la cuenta (401/403)."}
            if r2.status_code == 404:
                return {"ok": False, "error": "Cuenta no encontrada en el servidor de trading."}
            r2.raise_for_status()
            return {"ok": True, "account": r2.json()}
        except http.exceptions.Timeout:
            return {"ok": False, "error": "La cuenta MT5 puede estar desconectada de MetaAPI. Verifica en el panel."}
        except Exception as e:
            return {"ok": False, "error": f"No se pudo conectar a la cuenta: {e}"}

    def _url(self, path: str) -> str:
        return f"{self._base}/{path}"

    def get(self, path: str, params=None):
        r = http.get(self._url(path), headers=self._headers,
                     params=params, timeout=20)
        r.raise_for_status()
        return r.json()

    def post(self, path: str, data: dict):
        r = http.post(self._url(path), headers=self._headers,
                      json=data, timeout=20)
        r.raise_for_status()
        return r.json()


ma = MetaAPIClient()

# ════════════════════════════════════════════════════════════════════
#  INDICADORES
# ════════════════════════════════════════════════════════════════════
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def atr(df: pd.DataFrame, n: int) -> pd.Series:
    h, l, c = df.high, df.low, df.close
    pc = c.shift(1)
    tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean()

def rsi(s: pd.Series, n: int) -> pd.Series:
    d  = s.diff()
    g  = d.clip(lower=0).ewm(com=n-1, adjust=False).mean()
    ls = (-d).clip(lower=0).ewm(com=n-1, adjust=False).mean()
    return 100 - 100 / (1 + g / ls.replace(0, 1e-9))

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_mid"] = ema(df.close, CFG["kc_period"])
    a = atr(df, CFG["atr_period"])
    df["kc_up"]  = df.ema_mid + CFG["kc_atr_mult"] * a
    df["kc_dn"]  = df.ema_mid - CFG["kc_atr_mult"] * a
    df["rsi"]    = rsi(df.close, CFG["rsi_period"])
    return df.dropna()

def detect_signal(df: pd.DataFrame):
    if len(df) < CFG["kc_period"] + 5: return None
    d, d1, d2 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    body  = abs(d.close - d.open)
    rng   = max(d.high - d.low, 1e-10)
    strong     = body / rng > 0.40
    bull_break = d1.close > d1.kc_up and d.close > d.kc_up
    bear_break = d1.close < d1.kc_dn and d.close < d.kc_dn
    rsi_up   = (d2.rsi < CFG["rsi_mid"] <= d1.rsi) or (d1.rsi < CFG["rsi_mid"] <= d.rsi)
    rsi_down = (d2.rsi > CFG["rsi_mid"] >= d1.rsi) or (d1.rsi > CFG["rsi_mid"] >= d.rsi)
    rsi_bull = d.rsi > CFG["rsi_mid"]
    rsi_bear = d.rsi < CFG["rsi_mid"]
    checks = [
        {"label": "2+ cierres sobre KC Superior" if bull_break else "2+ cierres bajo KC Inferior",
         "ok": bool(bull_break or bear_break)},
        {"label": "RSI cruzó nivel 50", "ok": bool(rsi_up or rsi_down)},
        {"label": "Vela con cuerpo fuerte (>40%)", "ok": bool(strong)},
        {"label": "RSI alineado con dirección",
         "ok": bool(rsi_bull if bull_break else rsi_bear if bear_break else False)},
    ]
    STATE["checklist"] = checks
    if bull_break and (rsi_up or rsi_bull) and strong:  return "BUY"
    if bear_break and (rsi_down or rsi_bear) and strong: return "SELL"
    return None

# ════════════════════════════════════════════════════════════════════
#  METAAPI HELPERS
# ════════════════════════════════════════════════════════════════════
def pip_size(sym: str) -> float:
    sym = sym.upper()
    if any(x in sym for x in ["JPY", "HUF", "KRW", "CLP"]):
        return 0.01
    if any(x in sym for x in ["XAU", "GOLD"]):
        return 0.01
    if "XAG" in sym:
        return 0.001
    if any(x in sym for x in ["BTC", "ETH", "LTC", "XRP"]):
        return 1.0
    if any(x in sym for x in ["NAS", "SPX", "DAX", "DOW", "NDX", "SP500", "US30", "GER40"]):
        return 1.0
    return 0.0001  # Forex estándar

def get_candles(sym: str, tf_str: str, count: int = 150) -> pd.DataFrame:
    tf = TF_MAP.get(tf_str, "1m")
    try:
        data = ma.get(
            f"symbols/{sym}/candles/{tf}",
            params={"limit": count, "keepDownloadingTime": "2020-01-01T00:00:00.000Z"}
        )
    except Exception as e:
        s_log(f"Error obteniendo velas [{sym} {tf}]: {e}", "ERROR")
        return pd.DataFrame()
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"])
    df = df.rename(columns={"tickVolume": "vol"})
    needed = [c for c in ["time","open","high","low","close","vol"] if c in df.columns]
    if "vol" not in df.columns:
        df["vol"] = 0
    return df[["time","open","high","low","close","vol"]].reset_index(drop=True)

def get_hist_candles(sym: str, tf_str: str, d_from: datetime, d_to: datetime) -> pd.DataFrame:
    """Obtiene velas históricas paginando de 1000 en 1000."""
    tf      = TF_MAP.get(tf_str, "1m")
    all_rows= []
    current = d_from

    while current < d_to:
        start_str = current.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        try:
            data = ma.get(
                f"symbols/{sym}/candles/{tf}",
                params={"startTime": start_str, "limit": 1000}
            )
        except Exception as e:
            s_log(f"Error paginando historial [{sym} {tf}]: {e}", "WARN")
            break
        if not data:
            break
        all_rows.extend(data)
        last_time = pd.to_datetime(data[-1]["time"])
        if len(data) < 1000 or last_time >= pd.Timestamp(d_to).tz_localize(None):
            break
        current = last_time.to_pydatetime().replace(tzinfo=None) + timedelta(minutes=1)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    df = df.rename(columns={"tickVolume": "vol"})
    if "vol" not in df.columns:
        df["vol"] = 0
    d_to_naive = d_to.replace(tzinfo=None) if hasattr(d_to, 'tzinfo') and d_to.tzinfo else d_to
    df = df[df["time"] <= pd.Timestamp(d_to_naive)]
    return df[["time","open","high","low","close","vol"]].reset_index(drop=True)

def account_dict() -> dict:
    try:
        i = ma.get("account-information")
        return dict(
            login=i.get("login", ""),
            name=i.get("name", ""),
            broker=i.get("broker", ""),
            balance=round(i.get("balance", 0), 2),
            equity=round(i.get("equity", 0), 2),
            margin=round(i.get("margin", 0), 2),
            free_margin=round(i.get("freeMargin", 0), 2),
            profit=round(i.get("equity", 0) - i.get("balance", 0), 2),
            currency=i.get("currency", "USD"),
            leverage=i.get("leverage", 100),
            server=i.get("server", ""),
        )
    except Exception as e:
        s_log(f"Error account_dict: {e}", "ERROR")
        return {}

def positions_list() -> list:
    try:
        ps = ma.get("positions") or []
        return [dict(
            ticket=p["id"],
            symbol=p["symbol"],
            type="BUY" if p["type"] == "POSITION_TYPE_BUY" else "SELL",
            vol=p["volume"],
            open_price=round(p["openPrice"], 5),
            sl=round(p.get("stopLoss") or 0, 5),
            tp=round(p.get("takeProfit") or 0, 5),
            profit=round(p.get("profit", 0), 2),
            swap=round(p.get("swap", 0), 2),
            time=p.get("time", "")[:19].replace("T", " "),
            magic=p.get("magic", 0),
            comment=p.get("comment", ""),
        ) for p in ps]
    except Exception as e:
        s_log(f"Error positions_list: {e}", "ERROR")
        return []

def orders_list() -> list:
    try:
        os_ = ma.get("orders") or []
        return [dict(
            ticket=o["id"],
            symbol=o["symbol"],
            type=o.get("type", ""),
            vol=o.get("volume", 0),
            price=round(o.get("openPrice") or 0, 5),
            sl=round(o.get("stopLoss") or 0, 5),
            tp=round(o.get("takeProfit") or 0, 5),
            time=o.get("time", "")[:19].replace("T", " "),
        ) for o in os_]
    except Exception as e:
        s_log(f"Error orders_list: {e}", "ERROR")
        return []

def history_deals(days: int = 7) -> list:
    try:
        d_from = datetime.now(timezone.utc) - timedelta(days=days)
        d_to   = datetime.now(timezone.utc)
        start  = d_from.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        end    = d_to.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        deals  = ma.get(f"history-deals/time/{start}/{end}") or []
        out = []
        for d in deals:
            if d.get("type") not in ("DEAL_TYPE_BUY", "DEAL_TYPE_SELL"):
                continue
            out.append(dict(
                ticket=d.get("id", ""),
                order=d.get("orderId", ""),
                symbol=d.get("symbol", ""),
                type="BUY" if d["type"] == "DEAL_TYPE_BUY" else "SELL",
                vol=d.get("volume", 0),
                price=round(d.get("price", 0), 5),
                profit=round(d.get("profit", 0), 2),
                swap=round(d.get("swap", 0), 2),
                commission=round(d.get("commission", 0), 2),
                time=d.get("time", "")[:19].replace("T", " "),
                comment=d.get("comment", ""),
            ))
        return list(reversed(out))
    except Exception as e:
        s_log(f"Error history_deals: {e}", "ERROR")
        return []

# ════════════════════════════════════════════════════════════════════
#  TRADE EXECUTION
# ════════════════════════════════════════════════════════════════════
def open_trade(signal: str, sym=None, lot=None, sl_p=None, tp_p=None) -> dict:
    sym  = sym  or CFG["symbol"]
    lot  = lot  or CFG["lot"]
    sl_p = sl_p or CFG["sl_pips"]
    tp_p = tp_p or CFG["tp_pips"]
    pip  = pip_size(sym)

    # Obtener precio actual
    try:
        tick = ma.get(
            f"symbols/{sym}/current-price",
            params={"keepSubscriptionAlive": "false"}
        )
    except Exception as e:
        return {"ok": False, "error": f"No se pudo obtener precio de {sym}: {e}"}

    if signal == "BUY":
        price  = tick["ask"]
        sl     = round(price - sl_p * pip, 5)
        tp     = round(price + tp_p * pip, 5)
        action = "ORDER_TYPE_BUY"
    else:
        price  = tick["bid"]
        sl     = round(price + sl_p * pip, 5)
        tp     = round(price - tp_p * pip, 5)
        action = "ORDER_TYPE_SELL"

    body = {
        "actionType": action,
        "symbol":     sym,
        "volume":     float(lot),
        "stopLoss":   sl,
        "takeProfit": tp,
        "comment":    "KC_RSI",
        "magic":      CFG["magic"],
    }
    try:
        res = ma.post("trade", body)
    except Exception as e:
        s_log(f"✗ Open trade error: {e}", "ERROR")
        return {"ok": False, "error": str(e)}

    if res.get("numericCode") != 10009:
        err = res.get("message", "Error desconocido")
        s_log(f"✗ Open trade failed: {err}", "ERROR")
        return {"ok": False, "error": err}

    STATE["trades_today"] += 1
    order_id = res.get("orderId", "?")
    s_log(f"✅ {signal} {sym} {lot}lot @ {price:.5f} | SL:{sl:.5f} TP:{tp:.5f} #{order_id}", "OK")
    return {"ok": True, "ticket": order_id, "price": price, "sl": sl, "tp": tp}

def close_trade(ticket: str) -> dict:
    body = {"actionType": "POSITION_CLOSE_ID", "positionId": str(ticket)}
    try:
        res = ma.post("trade", body)
    except Exception as e:
        s_log(f"✗ Close failed: {e}", "ERROR")
        return {"ok": False, "error": str(e)}

    if res.get("numericCode") != 10009:
        err = res.get("message", "Error desconocido")
        s_log(f"✗ Close failed: {err}", "ERROR")
        return {"ok": False, "error": err}

    s_log(f"❎ Cerrado #{ticket}", "WARN")
    return {"ok": True}

def close_all() -> list:
    ps = positions_list()
    return [{"ticket": p["ticket"], **close_trade(str(p["ticket"]))} for p in ps]

def modify_trade(ticket: str, sl: float, tp: float) -> dict:
    body = {
        "actionType": "POSITION_MODIFY",
        "positionId": str(ticket),
        "stopLoss":   sl,
        "takeProfit": tp,
    }
    try:
        res = ma.post("trade", body)
    except Exception as e:
        s_log(f"✗ Modify failed: {e}", "ERROR")
        return {"ok": False, "error": str(e)}

    ok = res.get("numericCode") == 10009
    if ok:
        s_log(f"✏️  #{ticket} SL:{sl:.5f} TP:{tp:.5f}", "OK")
    else:
        s_log(f"✗ Modify failed: {res.get('message')}", "ERROR")
    return {"ok": ok}

# ════════════════════════════════════════════════════════════════════
#  BOT LOOP
# ════════════════════════════════════════════════════════════════════
def bot_loop():
    s_log("🤖 Bot KC+RSI iniciado", "OK")
    while STATE["bot_running"] and STATE["connected"]:
        try:
            sym = CFG["symbol"]
            df  = get_candles(sym, CFG["timeframe"], 200)
            if df.empty:
                time.sleep(5)
                continue
            df  = add_indicators(df)
            sig = detect_signal(df)
            STATE["signal"] = sig

            # Velas para dashboard
            tail = df.tail(80)
            STATE["candles"] = (
                tail[["time","open","high","low","close","ema_mid","kc_up","kc_dn","rsi","vol"]]
                .assign(time=tail["time"].dt.strftime("%H:%M"))
                .round(5)
                .to_dict("records")
            )

            # Actualizar estado
            STATE["positions"] = positions_list()
            STATE["orders"]    = orders_list()
            acc = account_dict()
            STATE["account"]   = acc

            if acc.get("equity"):
                STATE["equity_hist"].append({
                    "t": datetime.now().strftime("%H:%M:%S"),
                    "e": acc["equity"]
                })
                if len(STATE["equity_hist"]) > 500:
                    STATE["equity_hist"].pop(0)

            # Ejecutar señal si hay slot disponible
            open_bot = [p for p in STATE["positions"] if p.get("magic") == CFG["magic"]]
            if sig and len(open_bot) < CFG["max_open"]:
                s_log(f"⚡ Señal {sig} detectada en {sym}", "OK")
                open_trade(sig)

            # Tick actual
            try:
                tick = ma.get(
                    f"symbols/{sym}/current-price",
                    params={"keepSubscriptionAlive": "false"}
                )
                bid, ask = tick["bid"], tick["ask"]
                STATE["last_tick"] = {
                    "bid":    round(bid, 5),
                    "ask":    round(ask, 5),
                    "spread": round((ask - bid) / pip_size(sym), 1),
                    "time":   tick.get("time", "")[:19].replace("T", " "),
                }
            except Exception:
                pass

        except Exception as e:
            s_log(f"Bot error: {e}", "ERROR")
            STATE["error"] = str(e)

        time.sleep(CFG["poll_secs"])
    s_log("🛑 Bot detenido", "WARN")

# ════════════════════════════════════════════════════════════════════
#  BACKTEST ENGINE
# ════════════════════════════════════════════════════════════════════
def run_backtest(sym, tf_str, days, lot, sl_p, tp_p, init_balance=10000.0):
    d_to   = datetime.utcnow()
    d_from = d_to - timedelta(days=int(days))
    s_log(f"📊 Backtest {sym} {tf_str} | {d_from.date()} → {d_to.date()}")
    df = get_hist_candles(sym, tf_str, d_from, d_to)
    if df.empty or len(df) < 60:
        return {"error": "Datos insuficientes. Verifica el símbolo y la conexión MetaAPI."}
    df = add_indicators(df)
    pip  = pip_size(sym)
    sl_d, tp_d = sl_p * pip, tp_p * pip
    trades, equity_curve = [], []
    bal  = init_balance; peak = bal
    in_trade = False; entry_price = tp = sl = 0.0; ttype = ""; ei = 0
    wins = losses = 0

    for i in range(CFG["kc_period"] + 5, len(df)):
        row = df.iloc[i]
        if not in_trade:
            seg = df.iloc[max(0, i-40): i+1]
            sig = detect_signal(seg)
            if sig:
                in_trade = True; ttype = sig
                entry_price = row.close; ei = i
                if sig == "BUY": sl = entry_price - sl_d; tp = entry_price + tp_d
                else:            sl = entry_price + sl_d; tp = entry_price - tp_d
        else:
            hit_tp = (ttype=="BUY" and row.high >= tp) or (ttype=="SELL" and row.low  <= tp)
            hit_sl = (ttype=="BUY" and row.low  <= sl) or (ttype=="SELL" and row.high >= sl)
            if hit_tp or hit_sl:
                ep   = tp if hit_tp else sl
                pips = ((ep - entry_price) / pip) if ttype=="BUY" else ((entry_price - ep) / pip)
                pnl  = round(pips * lot * 10, 2)
                bal  = round(bal + pnl, 2)
                res  = "TP" if hit_tp else "SL"
                if hit_tp: wins += 1
                else:      losses += 1
                if bal > peak: peak = bal
                dd = round((peak - bal) / peak * 100, 2)
                trades.append(dict(
                    n=len(trades)+1,
                    entry_time=df.iloc[ei].time.strftime("%Y-%m-%d %H:%M"),
                    exit_time=row.time.strftime("%Y-%m-%d %H:%M"),
                    type=ttype, entry=round(entry_price, 5),
                    exit=round(ep, 5), pips=round(pips, 1),
                    pnl=pnl, result=res, balance=bal, drawdown=dd,
                ))
                equity_curve.append({"t": row.time.strftime("%m-%d %H:%M"), "e": bal})
                in_trade = False

    total      = wins + losses
    pnls       = [t["pnl"] for t in trades]
    gross_win  = sum(p for p in pnls if p > 0)
    gross_loss = abs(sum(p for p in pnls if p < 0))
    max_dd     = max((t["drawdown"] for t in trades), default=0)
    consec_w = consec_l = cw = cl = 0
    for t in trades:
        if t["result"] == "TP": cw+=1; cl=0; consec_w=max(consec_w, cw)
        else:                   cl+=1; cw=0; consec_l=max(consec_l, cl)

    return dict(
        symbol=sym, timeframe=tf_str,
        period=f"{d_from.date()} → {d_to.date()}",
        total_bars=len(df), total_trades=total,
        wins=wins, losses=losses,
        win_rate=round(wins/total*100, 1) if total else 0,
        net_pnl=round(bal-init_balance, 2),
        gross_win=round(gross_win, 2), gross_loss=round(gross_loss, 2),
        profit_factor=round(gross_win/max(gross_loss, 0.01), 2),
        avg_win=round(gross_win/max(wins, 1), 2),
        avg_loss=round(gross_loss/max(losses, 1), 2),
        max_drawdown=max_dd,
        consec_wins=consec_w, consec_losses=consec_l,
        trades=trades[-100:],
        equity_curve=equity_curve[-300:],
    )

# ════════════════════════════════════════════════════════════════════
#  FLASK API
# ════════════════════════════════════════════════════════════════════
app = Flask(__name__)
CORS(app)

@app.route("/")
def index():
    return Response(DASHBOARD_HTML, mimetype="text/html")

@app.route("/api/connect", methods=["POST"])
def api_connect():
    d          = request.json or {}
    token      = d.get("token", "").strip()
    account_id = d.get("account_id", "").strip()
    if not token or not account_id:
        return jsonify({"ok": False, "error": "Debes proporcionar token y account_id."})
    CFG["token"]      = token
    CFG["account_id"] = account_id
    result = ma.setup(token, account_id)
    if not result["ok"]:
        s_log(f"Conexión fallida: {result['error']}", "ERROR")
        return jsonify(result)
    raw = result["account"]
    acc = dict(
        login=raw.get("login", ""),
        name=raw.get("name", ""),
        broker=raw.get("broker", ""),
        balance=round(raw.get("balance", 0), 2),
        equity=round(raw.get("equity", 0), 2),
        margin=round(raw.get("margin", 0), 2),
        free_margin=round(raw.get("freeMargin", 0), 2),
        profit=round(raw.get("equity", 0) - raw.get("balance", 0), 2),
        currency=raw.get("currency", "USD"),
        leverage=raw.get("leverage", 100),
        server=raw.get("server", ""),
    )
    STATE["account"]   = acc
    STATE["connected"] = True
    s_log(f"✅ Conectado: {acc['name']} | {acc['balance']} {acc['currency']} | región: {ma.region}", "OK")
    return jsonify({"ok": True, "account": acc})

@app.route("/api/disconnect", methods=["POST"])
def api_disconnect():
    STATE["bot_running"] = False
    STATE["connected"]   = False
    s_log("Desconectado", "WARN")
    return jsonify({"ok": True})

@app.route("/api/status")
def api_status():
    return jsonify({k: STATE[k] for k in (
        "connected","bot_running","account","positions","orders",
        "signal","checklist","last_tick","error","trades_today","equity_hist"
    )})

@app.route("/api/candles")
def api_candles():
    return jsonify(STATE["candles"])

@app.route("/api/history")
def api_history():
    days = int(request.args.get("days", 7))
    return jsonify(history_deals(days))

@app.route("/api/log")
def api_log():
    return jsonify(STATE["log"][:100])

@app.route("/api/bot/start", methods=["POST"])
def api_bot_start():
    if not STATE["connected"]: return jsonify({"ok": False, "error": "No conectado"})
    if STATE["bot_running"]:   return jsonify({"ok": False, "error": "El bot ya está corriendo"})
    STATE["bot_running"] = True
    threading.Thread(target=bot_loop, daemon=True).start()
    return jsonify({"ok": True})

@app.route("/api/bot/stop", methods=["POST"])
def api_bot_stop():
    STATE["bot_running"] = False
    return jsonify({"ok": True})

@app.route("/api/trade/open", methods=["POST"])
def api_trade_open():
    if not STATE["connected"]: return jsonify({"ok": False, "error": "No conectado"})
    d = request.json or {}
    return jsonify(open_trade(
        d.get("signal", "BUY").upper(),
        d.get("symbol"), d.get("lot"),
        d.get("sl_pips"), d.get("tp_pips"),
    ))

@app.route("/api/trade/close", methods=["POST"])
def api_trade_close():
    d = request.json or {}
    if d.get("ticket"):
        return jsonify(close_trade(str(d["ticket"])))
    return jsonify({"results": close_all()})

@app.route("/api/trade/modify", methods=["POST"])
def api_trade_modify():
    d = request.json or {}
    return jsonify(modify_trade(str(d["ticket"]), float(d["sl"]), float(d["tp"])))

@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    if request.method == "GET":
        return jsonify({k: CFG[k] for k in CFG})
    d = request.json or {}
    for k in ("symbol","timeframe","lot","sl_pips","tp_pips","max_open","poll_secs"):
        if k in d:
            CFG[k] = (float(d[k]) if k == "lot"
                      else int(d[k]) if k in ("sl_pips","tp_pips","max_open","poll_secs")
                      else d[k])
    s_log(f"Config guardada: {CFG['symbol']} {CFG['timeframe']} lot={CFG['lot']}", "OK")
    return jsonify({"ok": True, "config": CFG})

@app.route("/api/symbols")
def api_symbols():
    popular = ["EURUSD","GBPUSD","USDJPY","XAUUSD","BTCUSD","USDCAD",
               "AUDUSD","USDCHF","GBPJPY","EURJPY","EURGBP","NZDUSD"]
    if not STATE["connected"]:
        return jsonify(popular)
    try:
        all_s = ma.get("symbols") or []
        return jsonify(
            [s for s in popular if s in all_s] +
            [s for s in all_s if s not in popular][:30]
        )
    except Exception:
        return jsonify(popular)

@app.route("/api/backtest", methods=["POST"])
def api_backtest():
    if not STATE["connected"]: return jsonify({"error": "No conectado"})
    if STATE["bt_running"]:    return jsonify({"error": "Ya hay un backtest corriendo"})
    d = request.json or {}
    STATE["bt_running"] = True
    STATE["backtest"]   = None
    def _run():
        try:
            STATE["backtest"] = run_backtest(
                d.get("symbol", CFG["symbol"]),
                d.get("timeframe", "M1"),
                d.get("days", 30),
                float(d.get("lot", CFG["lot"])),
                int(d.get("sl_pips", CFG["sl_pips"])),
                int(d.get("tp_pips", CFG["tp_pips"])),
            )
        except Exception as e:
            STATE["backtest"] = {"error": str(e)}
        finally:
            STATE["bt_running"] = False
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"ok": True})

@app.route("/api/backtest/result")
def api_bt_result():
    return jsonify({"running": STATE["bt_running"], "result": STATE["backtest"]})

# ════════════════════════════════════════════════════════════════════
#  DASHBOARD HTML — EMBEBIDO
# ════════════════════════════════════════════════════════════════════
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="es"><head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>KC+RSI · MetaAPI Bot</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#05080f;--bg1:#080c18;--bg2:#0c1120;--bg3:#101628;--bg4:#141c30;
  --b:#1a2236;--b2:#212d42;--b3:#2a3a52;
  --t:#b8cce0;--t2:#5a7090;--t3:#2e4060;--t4:#18283c;
  --c:#00d4ff;--g:#00ff88;--r:#ff3355;--y:#ffc840;--p:#9b6dff;--o:#ff8c40;
  --gd:rgba(0,255,136,.1);--rd:rgba(255,51,85,.1);--cd:rgba(0,212,255,.08);--yd:rgba(255,200,64,.1);
  --font-mono:'IBM Plex Mono',monospace;--font-sans:'IBM Plex Sans',sans-serif;
  --r4:4px;--r6:6px;--r8:8px;--r12:12px;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--t);font-family:var(--font-mono);font-size:11px;min-height:100vh;overflow-x:hidden}
.hdr{display:flex;justify-content:space-between;align-items:center;padding:0 16px;height:48px;background:var(--bg1);border-bottom:1px solid var(--b);position:sticky;top:0;z-index:100}
.hdr-brand{display:flex;align-items:center;gap:12px}
.hdr-logo{font-size:15px;font-weight:700;color:var(--c);letter-spacing:3px}
.hdr-sub{font-size:9px;color:var(--t3);letter-spacing:2px}
.hdr-right{display:flex;align-items:center;gap:16px}
.conn-pill{display:flex;align-items:center;gap:6px;padding:4px 10px;border-radius:20px;font-size:9px;letter-spacing:1px;border:1px solid var(--b2)}
.conn-pill.on{background:rgba(0,255,136,.06);border-color:rgba(0,255,136,.3);color:var(--g)}
.conn-pill.off{background:rgba(255,51,85,.06);border-color:rgba(255,51,85,.2);color:var(--r)}
.dot{width:6px;height:6px;border-radius:50%;flex-shrink:0}
.dot.on{background:var(--g);box-shadow:0 0 8px var(--g);animation:pulse 2s infinite}
.dot.off{background:var(--r)}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}
.nav{display:flex;background:var(--bg1);border-bottom:1px solid var(--b);padding:0 8px;gap:2px}
.ntab{padding:10px 16px;cursor:pointer;font-size:10px;letter-spacing:1.5px;color:var(--t3);border-bottom:2px solid transparent;transition:.15s;white-space:nowrap}
.ntab:hover{color:var(--t2)}
.ntab.on{color:var(--c);border-bottom-color:var(--c)}
.page{display:none;padding:12px;animation:fadeIn .2s}
.page.on{display:block}
@keyframes fadeIn{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.row{display:flex;gap:10px;margin-bottom:10px;flex-wrap:wrap}
.col{flex:1;min-width:0}
.col2{flex:2;min-width:0}
.col3{flex:3;min-width:0}
.card{background:var(--bg1);border:1px solid var(--b);border-radius:var(--r8);padding:12px}
.card-hd{font-size:8px;letter-spacing:3px;color:var(--t3);text-transform:uppercase;margin-bottom:10px;display:flex;justify-content:space-between;align-items:center}
.kpi-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-bottom:10px}
.kpi{background:var(--bg2);border:1px solid var(--b);border-radius:var(--r6);padding:10px 12px}
.kpi-lbl{font-size:8px;letter-spacing:2px;color:var(--t3);margin-bottom:4px}
.kpi-val{font-size:19px;font-weight:700;line-height:1}
.kpi-sub{font-size:9px;color:var(--t3);margin-top:3px}
.sig-box{border-radius:var(--r8);padding:10px 14px;display:flex;align-items:center;gap:12px;margin-bottom:10px}
.sig-box.wait{background:var(--bg2);border:1px solid var(--b)}
.sig-box.buy{background:var(--gd);border:1px solid rgba(0,255,136,.3);animation:glow-g 2s infinite}
.sig-box.sell{background:var(--rd);border:1px solid rgba(255,51,85,.3);animation:glow-r 2s infinite}
@keyframes glow-g{0%,100%{box-shadow:0 0 0 rgba(0,255,136,0)}50%{box-shadow:0 0 16px rgba(0,255,136,.15)}}
@keyframes glow-r{0%,100%{box-shadow:0 0 0 rgba(255,51,85,0)}50%{box-shadow:0 0 16px rgba(255,51,85,.15)}}
.sig-icon{font-size:28px;line-height:1}
.sig-main{font-size:18px;font-weight:700;letter-spacing:2px}
.sig-detail{font-size:9px;color:var(--t2);margin-top:2px}
.btn{border:none;border-radius:var(--r6);padding:8px 16px;cursor:pointer;font-family:var(--font-mono);font-size:10px;font-weight:600;letter-spacing:1px;transition:.15s;display:inline-flex;align-items:center;gap:6px}
.btn:hover{opacity:.82;transform:translateY(-1px)}
.btn:active{transform:translateY(0)}
.btn:disabled{opacity:.3;cursor:not-allowed;transform:none}
.btn-g{background:var(--gd);border:1px solid rgba(0,255,136,.4);color:var(--g)}
.btn-r{background:var(--rd);border:1px solid rgba(255,51,85,.4);color:var(--r)}
.btn-c{background:var(--cd);border:1px solid rgba(0,212,255,.4);color:var(--c)}
.btn-y{background:var(--yd);border:1px solid rgba(255,200,64,.4);color:var(--y)}
.btn-p{background:rgba(155,109,255,.1);border:1px solid rgba(155,109,255,.4);color:var(--p)}
.btn-sm{padding:4px 10px;font-size:9px}
.btn-lg{padding:11px 24px;font-size:11px;width:100%;justify-content:center}
.btn-row{display:flex;gap:8px;flex-wrap:wrap}
.chk-item{display:flex;align-items:center;gap:8px;padding:6px 10px;border-radius:var(--r6);margin-bottom:5px;transition:.2s}
.chk-ok{background:rgba(0,255,136,.05);border:1px solid rgba(0,255,136,.15)}
.chk-no{background:rgba(255,51,85,.03);border:1px solid rgba(255,51,85,.08)}
.chk-ico{font-size:13px;width:14px;text-align:center}
.chk-lbl{font-size:10px}
.chk-all{margin-top:8px;padding:7px;border-radius:var(--r6);text-align:center;font-size:10px;font-weight:700;letter-spacing:1px}
.chk-all.on{background:var(--gd);border:1px solid rgba(0,255,136,.3);color:var(--g)}
.chk-all.off{background:var(--bg2);border:1px solid var(--b);color:var(--t3)}
.tbl-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:10px}
thead tr{border-bottom:1px solid var(--b2)}
th{padding:6px 8px;text-align:left;color:var(--t3);font-size:8px;letter-spacing:2px;font-weight:500;white-space:nowrap}
td{padding:6px 8px;border-bottom:1px solid var(--b);white-space:nowrap}
tbody tr:hover td{background:var(--bg2)}
.pos{color:var(--g);font-weight:600}
.neg{color:var(--r);font-weight:600}
.badge{padding:2px 7px;border-radius:3px;font-size:9px;font-weight:600;letter-spacing:1px}
.badge-buy{background:var(--gd);color:var(--g);border:1px solid rgba(0,255,136,.25)}
.badge-sell{background:var(--rd);color:var(--r);border:1px solid rgba(255,51,85,.25)}
.badge-tp{background:var(--gd);color:var(--g)}
.badge-sl{background:var(--rd);color:var(--r)}
.fg{margin-bottom:10px}
.fl{display:block;font-size:8px;letter-spacing:2px;color:var(--t2);margin-bottom:4px}
input,select{background:var(--bg2);border:1px solid var(--b2);color:var(--t);border-radius:var(--r4);padding:7px 10px;font-family:var(--font-mono);font-size:11px;width:100%;outline:none;transition:.15s}
input:focus,select:focus{border-color:var(--c)}
input[type=number]{-moz-appearance:textfield}
.form-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.logbox{background:var(--bg);border:1px solid var(--b);border-radius:var(--r6);height:160px;overflow-y:auto;padding:8px;line-height:1.8}
.logline{font-size:10px}
.lt{color:var(--t3);margin-right:8px}
.ch-wrap{position:relative;margin-top:8px}
.ch-h160{height:160px}
.ch-h200{height:200px}
.ch-h260{height:260px}
.sr{display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid var(--b)}
.sr:last-child{border-bottom:none}
.sk{color:var(--t2)}
.tick-bar{display:flex;gap:20px;padding:6px 16px;background:var(--bg2);border-bottom:1px solid var(--b);font-size:10px;align-items:center;overflow-x:auto}
.tick-item{display:flex;align-items:center;gap:6px;white-space:nowrap}
.tick-sym{color:var(--t2);font-size:9px}
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-track{background:var(--bg1)}
::-webkit-scrollbar-thumb{background:var(--b3);border-radius:2px}
@media(max-width:900px){.kpi-grid{grid-template-columns:repeat(3,1fr)}.col2,.col3{flex:unset;width:100%}}
@media(max-width:600px){.kpi-grid{grid-template-columns:repeat(2,1fr)}.col{flex:unset;width:100%}}
.modal-bg{display:none;position:fixed;inset:0;background:rgba(0,0,0,.7);z-index:200;align-items:center;justify-content:center}
.modal-bg.on{display:flex}
.modal{background:var(--bg2);border:1px solid var(--b2);border-radius:var(--r12);padding:20px;min-width:320px;max-width:480px;width:90%}
.modal-hd{font-size:13px;font-weight:600;color:var(--c);margin-bottom:16px;letter-spacing:1px}
</style>
</head>
<body>

<!-- TICK BAR -->
<div class="tick-bar" id="tick-bar">
  <div class="tick-item"><span class="tick-sym">SÍMBOLO</span><span id="tb-sym" style="color:var(--c)">—</span></div>
  <div class="tick-item"><span class="tick-sym">BID</span><span id="tb-bid">—</span></div>
  <div class="tick-item"><span class="tick-sym">ASK</span><span id="tb-ask">—</span></div>
  <div class="tick-item"><span class="tick-sym">SPREAD</span><span id="tb-spread">—</span></div>
  <div class="tick-item"><span class="tick-sym">BOT</span><span id="tb-bot" style="color:var(--r)">OFF</span></div>
  <div class="tick-item"><span class="tick-sym">TRADES HOY</span><span id="tb-today">0</span></div>
  <div class="tick-item" style="margin-left:auto"><span id="tb-time" style="color:var(--t3)"></span></div>
</div>

<!-- HEADER -->
<div class="hdr">
  <div class="hdr-brand">
    <div>
      <div class="hdr-logo">KC · RSI · MT5</div>
      <div class="hdr-sub">KELTNER CHANNELS + RSI · METAAPI CLOUD EDITION</div>
    </div>
  </div>
  <div class="hdr-right">
    <div id="conn-pill" class="conn-pill off"><span class="dot off" id="conn-dot"></span><span id="conn-lbl">DESCONECTADO</span></div>
    <span id="hdr-name" style="font-size:10px;color:var(--t2)">—</span>
  </div>
</div>

<!-- NAV -->
<div class="nav">
  <div class="ntab on"  onclick="tab('live')">📊 LIVE</div>
  <div class="ntab"     onclick="tab('positions')">📋 POSICIONES</div>
  <div class="ntab"     onclick="tab('history')">📜 HISTORIAL</div>
  <div class="ntab"     onclick="tab('backtest')">🔬 BACKTEST</div>
  <div class="ntab"     onclick="tab('config')">⚙️ CONFIG</div>
  <div class="ntab"     onclick="tab('connect')">🔌 CONEXIÓN</div>
</div>

<!-- ═══════════════ PAGE: LIVE ═══════════════ -->
<div id="page-live" class="page on">
  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-lbl">BALANCE</div><div class="kpi-val" id="kpi-bal" style="color:var(--c)">—</div><div class="kpi-sub" id="kpi-cur">—</div></div>
    <div class="kpi"><div class="kpi-lbl">EQUITY</div><div class="kpi-val" id="kpi-eq">—</div><div class="kpi-sub" id="kpi-eq-sub">—</div></div>
    <div class="kpi"><div class="kpi-lbl">P&L FLOTANTE</div><div class="kpi-val" id="kpi-pnl">—</div><div class="kpi-sub" id="kpi-pnl-sub">—</div></div>
    <div class="kpi"><div class="kpi-lbl">MARGEN LIBRE</div><div class="kpi-val" id="kpi-mfree" style="color:var(--t2)">—</div><div class="kpi-sub" id="kpi-lev">—</div></div>
    <div class="kpi"><div class="kpi-lbl">POSICIONES</div><div class="kpi-val" id="kpi-pos" style="color:var(--y)">0</div><div class="kpi-sub" id="kpi-vol">—</div></div>
  </div>
  <div class="row">
    <div class="col" style="min-width:240px">
      <div id="sig-box" class="sig-box wait">
        <div class="sig-icon" id="sig-ico">⏳</div>
        <div>
          <div class="sig-main" id="sig-main" style="color:var(--t3)">EN ESPERA</div>
          <div class="sig-detail" id="sig-detail">Monitoreando KC + RSI</div>
        </div>
      </div>
      <div class="card" style="margin-bottom:10px">
        <div class="card-hd">CONTROL DEL BOT</div>
        <div class="btn-row" style="margin-bottom:10px">
          <button class="btn btn-g" id="btn-bot" onclick="toggleBot()" style="flex:1">▶ INICIAR BOT</button>
        </div>
        <div class="btn-row">
          <button class="btn btn-g btn-sm" onclick="manualOpen('BUY')">▲ BUY</button>
          <button class="btn btn-r btn-sm" onclick="manualOpen('SELL')">▼ SELL</button>
          <button class="btn btn-y btn-sm" onclick="closeAll()">✕ CERRAR TODO</button>
        </div>
      </div>
      <div class="card">
        <div class="card-hd">CHECKLIST KC+RSI</div>
        <div id="checklist"><div style="color:var(--t3);font-size:10px;text-align:center;padding:12px">Esperando datos...</div></div>
      </div>
    </div>
    <div class="col2">
      <div class="card" style="margin-bottom:10px">
        <div class="card-hd">PRECIO + KELTNER CHANNELS (EMA20 ± 2ATR)<span id="ch-price-info" style="color:var(--t2)"></span></div>
        <div class="ch-wrap ch-h260" id="ch-price"></div>
      </div>
      <div class="card">
        <div class="card-hd">RSI (14) — FILTRO NIVEL 50<span id="rsi-val" style="color:var(--y)"></span></div>
        <div class="ch-wrap ch-h160" id="ch-rsi"></div>
      </div>
    </div>
    <div class="col" style="min-width:220px">
      <div class="card" style="margin-bottom:10px">
        <div class="card-hd">EQUITY EN VIVO</div>
        <div class="ch-wrap ch-h160" id="ch-equity"></div>
      </div>
      <div class="card">
        <div class="card-hd">POSICIONES ABIERTAS</div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>TIPO</th><th>PRECIO</th><th>P&L</th><th></th></tr></thead>
            <tbody id="pos-mini"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
  <div class="card">
    <div class="card-hd">LOG DEL SISTEMA <button class="btn btn-sm" style="background:var(--bg2);border:1px solid var(--b2);color:var(--t2)" onclick="clearLog()">LIMPIAR</button></div>
    <div class="logbox" id="logbox"></div>
  </div>
</div>

<!-- ═══════════════ PAGE: POSITIONS ═══════════════ -->
<div id="page-positions" class="page">
  <div class="row">
    <div class="col">
      <div class="card">
        <div class="card-hd">POSICIONES ABIERTAS <button class="btn btn-r btn-sm" onclick="closeAll()">✕ CERRAR TODAS</button></div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>TICKET</th><th>SÍMBOLO</th><th>TIPO</th><th>LOTE</th><th>APERTURA</th><th>SL</th><th>TP</th><th>P&L</th><th>SWAP</th><th>TIEMPO</th><th>ACCIÓN</th></tr></thead>
            <tbody id="pos-full"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
  <div class="row">
    <div class="col">
      <div class="card">
        <div class="card-hd">ÓRDENES PENDIENTES</div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>TICKET</th><th>SÍMBOLO</th><th>TIPO</th><th>LOTE</th><th>PRECIO</th><th>SL</th><th>TP</th><th>TIEMPO</th><th>ACCIÓN</th></tr></thead>
            <tbody id="orders-tbl"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
  <div id="modal-modify" class="modal-bg">
    <div class="modal">
      <div class="modal-hd">✏️ MODIFICAR POSICIÓN</div>
      <input type="hidden" id="mod-ticket"/>
      <div class="fg"><label class="fl">STOP LOSS</label><input type="number" id="mod-sl" step="0.00001" placeholder="0.00000"/></div>
      <div class="fg"><label class="fl">TAKE PROFIT</label><input type="number" id="mod-tp" step="0.00001" placeholder="0.00000"/></div>
      <div class="btn-row" style="margin-top:12px">
        <button class="btn btn-c btn-lg" onclick="submitModify()" style="flex:1">GUARDAR CAMBIOS</button>
        <button class="btn btn-sm" style="background:var(--bg2);border:1px solid var(--b2);color:var(--t2);padding:8px 16px" onclick="closeModal()">CANCELAR</button>
      </div>
    </div>
  </div>
</div>

<!-- ═══════════════ PAGE: HISTORY ═══════════════ -->
<div id="page-history" class="page">
  <div class="row" style="align-items:center;margin-bottom:10px">
    <div class="col">
      <div style="display:flex;gap:8px;align-items:center">
        <span style="color:var(--t2)">Días:</span>
        <select id="hist-days" style="width:100px" onchange="loadHistory()">
          <option value="1">1 día</option><option value="3">3 días</option>
          <option value="7" selected>7 días</option><option value="14">14 días</option>
          <option value="30">30 días</option><option value="90">90 días</option>
        </select>
        <button class="btn btn-c btn-sm" onclick="loadHistory()">ACTUALIZAR</button>
      </div>
    </div>
    <div style="display:flex;gap:16px;font-size:10px">
      <span>Operaciones: <span id="h-total" style="color:var(--c)">—</span></span>
      <span>P&L Total: <span id="h-pnl" style="color:var(--g)">—</span></span>
      <span>Comisiones: <span id="h-comm" style="color:var(--r)">—</span></span>
    </div>
  </div>
  <div class="card">
    <div class="card-hd">HISTORIAL DE OPERACIONES (MetaAPI Real)</div>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>#DEAL</th><th>TIEMPO</th><th>SÍMBOLO</th><th>TIPO</th><th>LOTE</th><th>PRECIO</th><th>P&L</th><th>SWAP</th><th>COMISIÓN</th><th>COMENTARIO</th></tr></thead>
        <tbody id="hist-tbl"><tr><td colspan="10" style="color:var(--t3);text-align:center;padding:20px">Carga el historial con el botón ACTUALIZAR</td></tr></tbody>
      </table>
    </div>
  </div>
</div>

<!-- ═══════════════ PAGE: BACKTEST ═══════════════ -->
<div id="page-backtest" class="page">
  <div class="row">
    <div class="col" style="min-width:260px">
      <div class="card">
        <div class="card-hd">PARÁMETROS</div>
        <div class="fg"><label class="fl">SÍMBOLO</label><input id="bt-sym" value="EURUSD"/></div>
        <div class="form-grid">
          <div class="fg"><label class="fl">TIMEFRAME</label>
            <select id="bt-tf">
              <option value="M1" selected>M1</option><option value="M5">M5</option>
              <option value="M15">M15</option><option value="M30">M30</option>
              <option value="H1">H1</option><option value="H4">H4</option><option value="D1">D1</option>
            </select>
          </div>
          <div class="fg"><label class="fl">DÍAS ATRÁS</label><input type="number" id="bt-days" value="30" min="1" max="365"/></div>
          <div class="fg"><label class="fl">LOTE</label><input type="number" id="bt-lot" value="0.01" step="0.01"/></div>
          <div class="fg"><label class="fl">SL PIPS</label><input type="number" id="bt-sl" value="14"/></div>
          <div class="fg"><label class="fl">TP PIPS</label><input type="number" id="bt-tp" value="24"/></div>
          <div class="fg"><label class="fl">BALANCE INICIAL</label><input type="number" id="bt-bal" value="10000"/></div>
        </div>
        <button class="btn btn-c btn-lg" id="btn-bt" onclick="startBacktest()">🔬 EJECUTAR BACKTEST</button>
        <div id="bt-prog-wrap" style="display:none;margin-top:10px">
          <div style="font-size:9px;color:var(--t2);margin-bottom:4px" id="bt-prog-lbl">Cargando datos MetaAPI...</div>
          <div style="background:var(--bg);border-radius:3px;height:5px;overflow:hidden">
            <div id="bt-prog-bar" style="height:100%;background:linear-gradient(90deg,var(--c),var(--p));border-radius:3px;width:0%;transition:width .4s"></div>
          </div>
        </div>
      </div>
    </div>
    <div class="col">
      <div class="card" style="margin-bottom:10px">
        <div class="card-hd">MÉTRICAS DE RENDIMIENTO</div>
        <div id="bt-stats"><div style="color:var(--t3);font-size:10px;text-align:center;padding:30px">Ejecuta un backtest para ver resultados</div></div>
      </div>
    </div>
    <div class="col" style="min-width:160px">
      <div class="card">
        <div class="card-hd">CALIFICACIÓN</div>
        <div id="bt-grade" style="text-align:center;padding:20px">
          <div style="font-size:60px;line-height:1">—</div>
          <div style="font-size:10px;color:var(--t3);margin-top:8px">Sin datos</div>
        </div>
      </div>
    </div>
  </div>
  <div class="card" style="margin-bottom:10px">
    <div class="card-hd">CURVA DE EQUITY</div>
    <div class="ch-wrap ch-h200" id="ch-bt-eq"></div>
  </div>
  <div class="card">
    <div class="card-hd">OPERACIONES DEL BACKTEST <span id="bt-tcount" style="color:var(--t2)"></span></div>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>#</th><th>ENTRADA</th><th>SALIDA</th><th>TIPO</th><th>OPEN</th><th>CLOSE</th><th>PIPS</th><th>P&L</th><th>BALANCE</th><th>RESULTADO</th></tr></thead>
        <tbody id="bt-trades"></tbody>
      </table>
    </div>
  </div>
</div>

<!-- ═══════════════ PAGE: CONFIG ═══════════════ -->
<div id="page-config" class="page">
  <div class="row">
    <div class="col">
      <div class="card">
        <div class="card-hd">PARÁMETROS DE TRADING</div>
        <div class="fg"><label class="fl">SÍMBOLO</label><select id="cfg-sym"></select></div>
        <div class="form-grid">
          <div class="fg"><label class="fl">TIMEFRAME</label>
            <select id="cfg-tf">
              <option value="M1" selected>M1 — 1 Minuto</option><option value="M5">M5 — 5 Minutos</option>
              <option value="M15">M15 — 15 Min</option><option value="M30">M30 — 30 Min</option>
              <option value="H1">H1 — 1 Hora</option><option value="H4">H4 — 4 Horas</option>
            </select>
          </div>
          <div class="fg"><label class="fl">LOTE</label><input type="number" id="cfg-lot" value="0.01" step="0.01" min="0.01"/></div>
          <div class="fg"><label class="fl">STOP LOSS (pips)</label><input type="number" id="cfg-sl" value="14" min="3"/></div>
          <div class="fg"><label class="fl">TAKE PROFIT (pips)</label><input type="number" id="cfg-tp" value="24" min="3"/></div>
          <div class="fg"><label class="fl">MÁX TRADES ABIERTOS</label><input type="number" id="cfg-max" value="1" min="1" max="10"/></div>
          <div class="fg"><label class="fl">INTERVALO REVISIÓN (seg)</label><input type="number" id="cfg-poll" value="8" min="3" max="60"/></div>
        </div>
        <button class="btn btn-c btn-lg" onclick="saveConfig()">💾 GUARDAR CONFIGURACIÓN</button>
        <div id="cfg-ok" style="display:none;color:var(--g);font-size:10px;text-align:center;margin-top:8px">✓ Configuración guardada</div>
      </div>
    </div>
    <div class="col">
      <div class="card" style="margin-bottom:10px">
        <div class="card-hd">PARÁMETROS DE INDICADORES</div>
        <div class="sr"><span class="sk">KC · Período EMA</span><span style="color:var(--c)">20</span></div>
        <div class="sr"><span class="sk">KC · Multiplicador ATR</span><span style="color:var(--c)">2.0×</span></div>
        <div class="sr"><span class="sk">KC · Período ATR</span><span style="color:var(--c)">10</span></div>
        <div class="sr"><span class="sk">RSI · Período</span><span style="color:var(--c)">14</span></div>
        <div class="sr"><span class="sk">RSI · Nivel filtro</span><span style="color:var(--y)">50</span></div>
        <div class="sr"><span class="sk">Breakout mínimo</span><span>2 cierres fuera KC</span></div>
        <div class="sr"><span class="sk">Confirmación vela</span><span>Cuerpo &gt;40% rango</span></div>
      </div>
      <div class="card" style="background:rgba(255,200,64,.04);border-color:rgba(255,200,64,.2)">
        <div class="card-hd" style="color:var(--y)">⚠️ ADVERTENCIA DE RIESGO</div>
        <div style="font-size:10px;color:var(--t2);line-height:1.8">
          Este bot opera con dinero real vía MetaAPI.<br>
          Usa siempre una cuenta demo primero.<br>
          El trading implica riesgo de pérdida.<br>
          Nunca arriesgues capital que no puedas perder.
        </div>
      </div>
    </div>
  </div>
</div>

<!-- ═══════════════ PAGE: CONNECT ═══════════════ -->
<div id="page-connect" class="page">
  <div class="row">
    <div class="col" style="max-width:420px">
      <div class="card">
        <div class="card-hd">CREDENCIALES METAAPI</div>
        <div class="fg">
          <label class="fl">METAAPI TOKEN</label>
          <input type="password" id="cn-token" placeholder="Token de app.metaapi.cloud → API Tokens"/>
        </div>
        <div class="fg">
          <label class="fl">ACCOUNT ID</label>
          <input id="cn-account-id" placeholder="ID de cuenta (panel MetaAPI)"/>
        </div>
        <div class="btn-row" style="margin-top:4px">
          <button class="btn btn-g btn-lg" id="btn-conn" onclick="doConnect()" style="flex:2">🔌 CONECTAR</button>
          <button class="btn btn-r btn-lg" onclick="doDisconnect()" style="flex:1">✕</button>
        </div>
        <div id="cn-msg" style="font-size:10px;text-align:center;margin-top:8px;min-height:14px"></div>
      </div>
    </div>
    <div class="col">
      <div class="card" style="margin-bottom:10px">
        <div class="card-hd">INFO DE CUENTA</div>
        <div id="acc-info"><div style="color:var(--t3);text-align:center;padding:20px">Sin conexión</div></div>
      </div>
      <div class="card">
        <div class="card-hd" style="color:var(--y)">📋 CÓMO OBTENER TUS CREDENCIALES</div>
        <div style="font-size:10px;color:var(--t2);line-height:2.3;background:var(--bg);padding:12px;border-radius:var(--r6);border:1px solid var(--b)">
          <span style="color:var(--c);font-weight:700">1.</span> Entra en <b style="color:var(--t)">app.metaapi.cloud</b> y crea una cuenta gratis<br>
          <span style="color:var(--c);font-weight:700">2.</span> En <b style="color:var(--t)">MetaApi → Accounts</b> → añade tu cuenta MT5 del broker<br>
          <span style="color:var(--c);font-weight:700">3.</span> Copia el <b style="color:var(--g)">Account ID</b> (UUID de la cuenta creada)<br>
          <span style="color:var(--c);font-weight:700">4.</span> En <b style="color:var(--t)">API Tokens</b> → crea un token y cópialo<br>
          <span style="color:var(--c);font-weight:700">5.</span> Pega ambos arriba y pulsa <b style="color:var(--g)">CONECTAR</b><br>
          <span style="color:var(--t3);">✓ El bot ya NO necesita MT5 instalado localmente</span>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let charts = {price:null, rsi:null, equity:null, btEq:null};
let botOn = false, connected = false;
let pollTimer = null, btPollTimer = null;

function tab(name) {
  document.querySelectorAll('.ntab').forEach((t,i)=>{
    t.classList.toggle('on',['live','positions','history','backtest','config','connect'][i]===name);
  });
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('on'));
  document.getElementById('page-'+name).classList.add('on');
  if(name==='config') loadSymbols();
  if(name==='history') loadHistory();
}

setInterval(()=>{ document.getElementById('tb-time').textContent=new Date().toLocaleTimeString('es'); },1000);

function startPoll(){ if(pollTimer)clearInterval(pollTimer); poll(); pollTimer=setInterval(poll,4000); }
function stopPoll(){ clearInterval(pollTimer); pollTimer=null; }

async function poll(){
  try{
    const [st,cv,lg]=await Promise.all([
      fetch('/api/status').then(r=>r.json()),
      fetch('/api/candles').then(r=>r.json()),
      fetch('/api/log').then(r=>r.json()),
    ]);
    applyStatus(st);
    if(cv&&cv.length){ applyCandles(cv); applyChecklist(cv); }
    applyLog(lg);
  }catch(e){}
}

function applyStatus(d){
  connected = d.connected;
  botOn = d.bot_running;
  const pill=document.getElementById('conn-pill');
  const dot=document.getElementById('conn-dot');
  const lbl=document.getElementById('conn-lbl');
  pill.className='conn-pill '+(connected?'on':'off');
  dot.className='dot '+(connected?'on':'off');
  lbl.textContent=connected?'CONECTADO':'DESCONECTADO';
  if(d.account&&d.account.name) document.getElementById('hdr-name').textContent=d.account.name+' · '+d.account.broker;
  if(d.last_tick){
    const t=d.last_tick;
    document.getElementById('tb-bid').textContent=t.bid||'—';
    document.getElementById('tb-ask').textContent=t.ask||'—';
    document.getElementById('tb-spread').textContent=t.spread?t.spread+'p':'—';
  }
  document.getElementById('tb-sym').textContent=d.account?.symbol||'—';
  document.getElementById('tb-bot').textContent=botOn?'ON ●':'OFF';
  document.getElementById('tb-bot').style.color=botOn?'var(--g)':'var(--r)';
  document.getElementById('tb-today').textContent=d.trades_today||0;
  const bb=document.getElementById('btn-bot');
  bb.textContent=botOn?'⏸ DETENER BOT':'▶ INICIAR BOT';
  bb.className='btn '+(botOn?'btn-r':'btn-g');
  const acc=d.account||{};
  if(acc.balance){
    set('kpi-bal',fmt(acc.balance),acc.balance>=0?'var(--c)':'var(--r)');
    set('kpi-cur',acc.currency||'');
    set('kpi-eq',fmt(acc.equity));
    const eq_pct=acc.balance?((acc.equity-acc.balance)/acc.balance*100).toFixed(2):'';
    set('kpi-eq-sub',(eq_pct>0?'+':'')+eq_pct+'%');
    const pnl=acc.profit||0;
    set('kpi-pnl',(pnl>=0?'+':'')+fmt(pnl),pnl>=0?'var(--g)':'var(--r)');
    set('kpi-pnl-sub','flotante');
    set('kpi-mfree',fmt(acc.free_margin));
    set('kpi-lev','1:'+acc.leverage);
    document.getElementById('acc-info').innerHTML=`
      <div class="sr"><span class="sk">Login</span><span style="color:var(--c)">${acc.login}</span></div>
      <div class="sr"><span class="sk">Nombre</span><span>${acc.name}</span></div>
      <div class="sr"><span class="sk">Broker</span><span>${acc.broker||'—'}</span></div>
      <div class="sr"><span class="sk">Balance</span><span class="pos">${fmt(acc.balance)} ${acc.currency}</span></div>
      <div class="sr"><span class="sk">Equity</span><span>${fmt(acc.equity)} ${acc.currency}</span></div>
      <div class="sr"><span class="sk">Margen utilizado</span><span>${fmt(acc.margin)}</span></div>
      <div class="sr"><span class="sk">Margen libre</span><span>${fmt(acc.free_margin)}</span></div>
      <div class="sr"><span class="sk">Apalancamiento</span><span>1:${acc.leverage}</span></div>
      <div class="sr"><span class="sk">Servidor</span><span style="color:var(--t2)">${acc.server||'—'}</span></div>
    `;
  }
  const pos=d.positions||[];
  set('kpi-pos',pos.length,pos.length?'var(--y)':'var(--t)');
  const vol=pos.reduce((s,p)=>s+p.vol,0);
  set('kpi-vol',vol?'vol '+vol.toFixed(2):'—');
  renderPosMini(pos);
  renderPosFullTable(pos);
  renderOrdersTable(d.orders||[]);
  applySignal(d.signal);
  if(d.equity_hist&&d.equity_hist.length) renderEquityChart(d.equity_hist);
}

function fmt(v){ return v!=null?'$'+parseFloat(v).toLocaleString('es',{minimumFractionDigits:2,maximumFractionDigits:2}):'—'; }
function set(id,val,color){ const el=document.getElementById(id); if(!el)return; el.textContent=val; if(color)el.style.color=color; }

let _lastSig=null;
function applySignal(sig){
  const box=document.getElementById('sig-box');
  const ico=document.getElementById('sig-ico');
  const main=document.getElementById('sig-main');
  const detail=document.getElementById('sig-detail');
  box.className='sig-box '+(sig==='BUY'?'buy':sig==='SELL'?'sell':'wait');
  ico.textContent=sig==='BUY'?'▲':sig==='SELL'?'▼':'⏳';
  main.textContent=sig==='BUY'?'SEÑAL BUY':sig==='SELL'?'SEÑAL SELL':'EN ESPERA';
  main.style.color=sig==='BUY'?'var(--g)':sig==='SELL'?'var(--r)':'var(--t3)';
  detail.textContent=sig?'Condiciones KC+RSI cumplidas':'Monitoreando mercado...';
  if(sig&&sig!==_lastSig) _lastSig=sig;
}

function applyChecklist(candles){
  const d=candles[candles.length-1], d1=candles[candles.length-2]||d, d2=candles[candles.length-3]||d1;
  const body=Math.abs(d.close-d.open), rng=Math.max(d.high-d.low,1e-10);
  const strong=body/rng>0.40;
  const bull=d1.close>d1.kc_up&&d.close>d.kc_up, bear=d1.close<d1.kc_dn&&d.close<d.kc_dn;
  const rsiUp=(d2.rsi<50&&d1.rsi>=50)||(d1.rsi<50&&d.rsi>=50);
  const rsiDn=(d2.rsi>50&&d1.rsi<=50)||(d1.rsi>50&&d.rsi<=50);
  const checks=[
    {label:`2+ cierres fuera KC (${bull?'ALCISTA':bear?'BAJISTA':'ninguno'})`, ok:bull||bear},
    {label:'RSI cruzó nivel 50', ok:rsiUp||rsiDn},
    {label:`Cuerpo vela fuerte (${(body/rng*100).toFixed(0)}% del rango)`, ok:strong},
    {label:'RSI alineado con dirección', ok:bull?d.rsi>50:bear?d.rsi<50:false},
  ];
  document.getElementById('rsi-val').textContent=' RSI: '+d.rsi?.toFixed(1);
  document.getElementById('ch-price-info').textContent=` | ${d.close?.toFixed(5)} | KC+ ${d.kc_up?.toFixed(5)} | KC- ${d.kc_dn?.toFixed(5)}`;
  const allOk=checks.every(c=>c.ok);
  document.getElementById('checklist').innerHTML=
    checks.map(c=>`<div class="chk-item ${c.ok?'chk-ok':'chk-no'}">
      <span class="chk-ico" style="color:${c.ok?'var(--g)':'var(--r)'}">${c.ok?'✓':'✗'}</span>
      <span class="chk-lbl" style="color:${c.ok?'var(--t)':'var(--t3)'}">${c.label}</span>
    </div>`).join('')+
    `<div class="chk-all ${allOk?'on':'off'}">${allOk?'✦ TODAS LAS CONDICIONES ACTIVAS':'Condiciones incompletas...'}</div>`;
}

function renderPosMini(pos){
  const tb=document.getElementById('pos-mini');
  if(!pos.length){ tb.innerHTML=`<tr><td colspan="4" style="color:var(--t3);text-align:center;padding:12px">Sin posiciones</td></tr>`; return; }
  tb.innerHTML=pos.map(p=>`<tr>
    <td><span class="badge badge-${p.type.toLowerCase()}">${p.type}</span></td>
    <td style="color:var(--t2)">${p.open_price}</td>
    <td class="${p.profit>=0?'pos':'neg'}">${p.profit>=0?'+':''}$${p.profit.toFixed(2)}</td>
    <td><button class="btn btn-r btn-sm" onclick="closeTrade('${p.ticket}')">✕</button></td>
  </tr>`).join('');
}

function renderPosFullTable(pos){
  const tb=document.getElementById('pos-full');
  if(!tb)return;
  if(!pos.length){ tb.innerHTML=`<tr><td colspan="11" style="color:var(--t3);text-align:center;padding:20px">Sin posiciones abiertas</td></tr>`; return; }
  tb.innerHTML=pos.map(p=>`<tr>
    <td style="color:var(--t2)">${p.ticket}</td>
    <td style="color:var(--c)">${p.symbol}</td>
    <td><span class="badge badge-${p.type.toLowerCase()}">${p.type}</span></td>
    <td>${p.vol}</td>
    <td>${p.open_price}</td>
    <td style="color:var(--r)">${p.sl}</td>
    <td style="color:var(--g)">${p.tp}</td>
    <td class="${p.profit>=0?'pos':'neg'}">${p.profit>=0?'+':''}$${p.profit.toFixed(2)}</td>
    <td style="color:var(--t3)">${p.swap}</td>
    <td style="color:var(--t3)">${p.time}</td>
    <td style="display:flex;gap:4px">
      <button class="btn btn-c btn-sm" onclick="openModify('${p.ticket}',${p.sl},${p.tp})">✏️</button>
      <button class="btn btn-r btn-sm" onclick="closeTrade('${p.ticket}')">✕</button>
    </td>
  </tr>`).join('');
}

function renderOrdersTable(orders){
  const tb=document.getElementById('orders-tbl');
  if(!tb)return;
  if(!orders.length){ tb.innerHTML=`<tr><td colspan="9" style="color:var(--t3);text-align:center;padding:16px">Sin órdenes pendientes</td></tr>`; return; }
  tb.innerHTML=orders.map(o=>`<tr>
    <td style="color:var(--t2)">${o.ticket}</td>
    <td style="color:var(--c)">${o.symbol}</td>
    <td>${o.type}</td><td>${o.vol}</td><td>${o.price}</td>
    <td style="color:var(--r)">${o.sl}</td>
    <td style="color:var(--g)">${o.tp}</td>
    <td style="color:var(--t3)">${o.time}</td>
    <td><button class="btn btn-r btn-sm" onclick="cancelOrder('${o.ticket}')">✕</button></td>
  </tr>`).join('');
}

async function loadHistory(){
  const days=document.getElementById('hist-days')?.value||7;
  const data=await fetch(`/api/history?days=${days}`).then(r=>r.json());
  const tb=document.getElementById('hist-tbl');
  if(!data.length){ tb.innerHTML=`<tr><td colspan="10" style="color:var(--t3);text-align:center;padding:20px">Sin operaciones en el período</td></tr>`; return; }
  let totPnl=0, totComm=0;
  tb.innerHTML=data.map(d=>{
    totPnl+=d.profit; totComm+=d.commission;
    return `<tr>
      <td style="color:var(--t2)">${d.ticket}</td>
      <td style="color:var(--t3)">${d.time}</td>
      <td style="color:var(--c)">${d.symbol}</td>
      <td><span class="badge badge-${d.type.toLowerCase()}">${d.type}</span></td>
      <td>${d.vol}</td><td>${d.price}</td>
      <td class="${d.profit>=0?'pos':'neg'}">${d.profit>=0?'+':''}$${d.profit.toFixed(2)}</td>
      <td style="color:var(--t3)">${d.swap}</td>
      <td style="color:var(--r)">${d.commission.toFixed(2)}</td>
      <td style="color:var(--t3);font-size:9px">${d.comment||''}</td>
    </tr>`;
  }).join('');
  set('h-total',data.length);
  const pEl=document.getElementById('h-pnl');
  pEl.textContent=(totPnl>=0?'+':'')+'$'+totPnl.toFixed(2);
  pEl.style.color=totPnl>=0?'var(--g)':'var(--r)';
  set('h-comm','$'+totComm.toFixed(2));
}

let _lastLogTS='';
function applyLog(logs){
  if(!logs||!logs.length)return;
  if(logs[0].t===_lastLogTS)return;
  _lastLogTS=logs[0].t;
  const colors={cyan:'var(--c)',green:'var(--g)',red:'var(--r)',yellow:'var(--y)'};
  document.getElementById('logbox').innerHTML=logs.slice(0,60).map(l=>
    `<div class="logline"><span class="lt">[${l.t}]</span><span style="color:${colors[l.c]||'var(--t2)'}"> ${l.msg}</span></div>`
  ).join('');
}
function clearLog(){ document.getElementById('logbox').innerHTML=''; }

const plotlyLayout={
  paper_bgcolor:'#05080f',plot_bgcolor:'#080c18',
  font:{family:'IBM Plex Mono, monospace',size:10,color:'#b8cce0'},
  margin:{l:50,r:20,t:30,b:40},
  hovermode:'x unified',
  xaxis:{gridcolor:'rgba(26,34,54,.8)',zeroline:false},
  yaxis:{gridcolor:'rgba(26,34,54,.8)',zeroline:false},
};

function applyCandles(cv){
  const times=cv.map(c=>c.time);
  const up=cv.map(c=>c.kc_up), dn=cv.map(c=>c.kc_dn), mid=cv.map(c=>c.ema_mid), rsiData=cv.map(c=>c.rsi);
  const candles={
    x:times,open:cv.map(c=>c.open),high:cv.map(c=>c.high),low:cv.map(c=>c.low),close:cv.map(c=>c.close),
    type:'candlestick',name:'Precio',
    increasing:{fillcolor:'rgba(0,255,136,.8)',line:{color:'#00ff88'}},
    decreasing:{fillcolor:'rgba(255,51,85,.8)',line:{color:'#ff3355'}},
  };
  Plotly.react('ch-price',[candles,
    {x:times,y:up,mode:'lines',name:'KC Superior',line:{color:'rgba(0,212,255,.4)',width:1,dash:'dash'}},
    {x:times,y:dn,mode:'lines',name:'KC Inferior',line:{color:'rgba(0,212,255,.4)',width:1,dash:'dash'}},
    {x:times,y:mid,mode:'lines',name:'EMA 20',line:{color:'rgba(0,212,255,.15)',width:1}},
  ],{...plotlyLayout,title:'Velas Japonesas + Keltner Channels'},{responsive:true,displayModeBar:false});
  Plotly.react('ch-rsi',[
    {x:times,y:rsiData,mode:'lines',name:'RSI',line:{color:'#9b6dff',width:2},fill:'tozeroy',fillcolor:'rgba(155,109,255,.06)'},
    {x:times,y:times.map(()=>50),mode:'lines',name:'Nivel 50',line:{color:'rgba(255,200,64,.5)',width:1.5,dash:'dash'}},
    {x:times,y:times.map(()=>70),mode:'lines',name:'Nivel 70',line:{color:'rgba(255,51,85,.3)',width:1,dash:'dash'}},
    {x:times,y:times.map(()=>30),mode:'lines',name:'Nivel 30',line:{color:'rgba(0,255,136,.3)',width:1,dash:'dash'}},
  ],{...plotlyLayout,yaxis:{min:0,max:100},title:'RSI (14)'},{responsive:true,displayModeBar:false});
}

function renderEquityChart(hist){
  const times=hist.slice(-120).map(h=>h.t), vals=hist.slice(-120).map(h=>h.e);
  Plotly.react('ch-equity',[{x:times,y:vals,mode:'lines+markers',name:'Equity',
    line:{color:'#00d4ff',width:2},marker:{size:4,color:'#00d4ff'},
    fill:'tozeroy',fillcolor:'rgba(0,212,255,.06)'}],
    {...plotlyLayout,title:'Equity en Vivo',yaxis:{...plotlyLayout.yaxis,tickformat:'$,.0f'}},
    {responsive:true,displayModeBar:false});
}

let btProg=0, btProgTimer=null;
async function startBacktest(){
  const btn=document.getElementById('btn-bt');
  btn.disabled=true; btn.textContent='⏳ Cargando datos MetaAPI...';
  document.getElementById('bt-prog-wrap').style.display='block';
  btProg=0; const bar=document.getElementById('bt-prog-bar');
  btProgTimer=setInterval(()=>{ btProg=Math.min(btProg+Math.random()*4,90); bar.style.width=btProg+'%'; },600);
  const payload={
    symbol:document.getElementById('bt-sym').value,
    timeframe:document.getElementById('bt-tf').value,
    days:document.getElementById('bt-days').value,
    lot:document.getElementById('bt-lot').value,
    sl_pips:document.getElementById('bt-sl').value,
    tp_pips:document.getElementById('bt-tp').value,
  };
  await fetch('/api/backtest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(btPollTimer)clearInterval(btPollTimer);
  btPollTimer=setInterval(async()=>{
    const r=await fetch('/api/backtest/result').then(x=>x.json());
    if(!r.running&&r.result){
      clearInterval(btPollTimer); clearInterval(btProgTimer);
      bar.style.width='100%';
      setTimeout(()=>document.getElementById('bt-prog-wrap').style.display='none',600);
      btn.disabled=false; btn.textContent='🔬 EJECUTAR BACKTEST';
      if(r.result.error){ alert('Error: '+r.result.error); return; }
      renderBacktest(r.result);
    }
  },1500);
}

function renderBacktest(r){
  const pnlC=r.net_pnl>=0?'var(--g)':'var(--r)';
  const pfC=r.profit_factor>=1.5?'var(--g)':r.profit_factor>=1?'var(--y)':'var(--r)';
  const wrC=r.win_rate>=55?'var(--g)':r.win_rate>=45?'var(--y)':'var(--r)';
  document.getElementById('bt-stats').innerHTML=`
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:12px">
      ${stat3('WIN RATE',r.win_rate+'%',wrC)}${stat3('P&L NETO',(r.net_pnl>=0?'+':'')+r.net_pnl,pnlC)}${stat3('PROFIT FACTOR',r.profit_factor,pfC)}
    </div>
    <div class="sr"><span class="sk">Período</span><span style="font-size:9px">${r.period}</span></div>
    <div class="sr"><span class="sk">Total barras</span><span>${(r.total_bars||0).toLocaleString()}</span></div>
    <div class="sr"><span class="sk">Total trades</span><span>${r.total_trades}</span></div>
    <div class="sr"><span class="sk">Ganadas / Perdidas</span><span><span class="pos">${r.wins}</span> / <span class="neg">${r.losses}</span></span></div>
    <div class="sr"><span class="sk">Win promedio</span><span class="pos">$${r.avg_win}</span></div>
    <div class="sr"><span class="sk">Loss promedio</span><span class="neg">$${r.avg_loss}</span></div>
    <div class="sr"><span class="sk">Max Drawdown</span><span style="color:${r.max_drawdown>20?'var(--r)':'var(--y)'}">${r.max_drawdown}%</span></div>
    <div class="sr"><span class="sk">Racha ganadora</span><span class="pos">${r.consec_wins}</span></div>
    <div class="sr"><span class="sk">Racha perdedora</span><span class="neg">${r.consec_losses}</span></div>
  `;
  const score=(r.win_rate>=55?2:r.win_rate>=45?1:0)+(r.profit_factor>=1.5?2:r.profit_factor>=1?1:0)+(r.max_drawdown<=10?2:r.max_drawdown<=20?1:0)+(r.net_pnl>0?1:0);
  const grades=[['F','var(--r)'],['D','var(--r)'],['C','var(--o)'],['B-','var(--y)'],['B','var(--y)'],['B+','var(--y)'],['A-','var(--g)'],['A','var(--g)']];
  const [gl,gc]=grades[Math.min(score,7)];
  document.getElementById('bt-grade').innerHTML=`<div style="font-size:64px;font-weight:800;color:${gc};line-height:1">${gl}</div><div style="font-size:9px;color:var(--t3);margin-top:8px">Score: ${score}/7</div>`;
  if(r.equity_curve&&r.equity_curve.length){
    const vals=r.equity_curve.map(e=>e.e);
    const col=vals[vals.length-1]>=vals[0]?'#00ff88':'#ff3355';
    Plotly.react('ch-bt-eq',[{x:r.equity_curve.map(e=>e.t),y:vals,mode:'lines+markers',
      line:{color:col,width:2},marker:{size:4,color:col},fill:'tozeroy',fillcolor:col+'18'}],
      {...plotlyLayout,title:'Curva de Equity - Backtest',yaxis:{...plotlyLayout.yaxis,tickformat:'$,.0f'}},
      {responsive:true,displayModeBar:false});
  }
  document.getElementById('bt-tcount').textContent=`(${r.trades.length} operaciones)`;
  document.getElementById('bt-trades').innerHTML=[...r.trades].reverse().map(t=>`<tr>
    <td style="color:var(--t3)">${t.n}</td>
    <td style="color:var(--t3);font-size:9px">${t.entry_time}</td>
    <td style="color:var(--t3);font-size:9px">${t.exit_time}</td>
    <td><span class="badge badge-${t.type.toLowerCase()}">${t.type}</span></td>
    <td>${t.entry}</td><td>${t.exit}</td>
    <td class="${t.pips>=0?'pos':'neg'}">${t.pips>=0?'+':''}${t.pips}p</td>
    <td class="${t.pnl>=0?'pos':'neg'}">${t.pnl>=0?'+':''}$${t.pnl}</td>
    <td style="color:var(--t2)">$${t.balance}</td>
    <td><span class="badge ${t.result==='TP'?'badge-tp':'badge-sl'}">${t.result}</span></td>
  </tr>`).join('');
}
function stat3(label,val,color){
  return `<div style="background:var(--bg);border:1px solid var(--b);border-radius:var(--r6);padding:10px;text-align:center">
    <div style="font-size:8px;letter-spacing:2px;color:var(--t3);margin-bottom:4px">${label}</div>
    <div style="font-size:20px;font-weight:700;color:${color}">${val}</div>
  </div>`;
}

async function loadSymbols(){
  const sel=document.getElementById('cfg-sym');
  if(sel.options.length>3)return;
  const syms=await fetch('/api/symbols').then(r=>r.json());
  sel.innerHTML=syms.map(s=>`<option value="${s}">${s}</option>`).join('');
  const cur=await fetch('/api/config').then(r=>r.json());
  sel.value=cur.symbol||'EURUSD';
  document.getElementById('cfg-tf').value=cur.timeframe||'M1';
  document.getElementById('cfg-lot').value=cur.lot||0.01;
  document.getElementById('cfg-sl').value=cur.sl_pips||14;
  document.getElementById('cfg-tp').value=cur.tp_pips||24;
  document.getElementById('cfg-max').value=cur.max_open||1;
  document.getElementById('cfg-poll').value=cur.poll_secs||8;
}
async function saveConfig(){
  const cfg={
    symbol:document.getElementById('cfg-sym').value,
    timeframe:document.getElementById('cfg-tf').value,
    lot:document.getElementById('cfg-lot').value,
    sl_pips:document.getElementById('cfg-sl').value,
    tp_pips:document.getElementById('cfg-tp').value,
    max_open:document.getElementById('cfg-max').value,
    poll_secs:document.getElementById('cfg-poll').value,
  };
  const r=await fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});
  const d=await r.json();
  if(d.ok){const el=document.getElementById('cfg-ok'); el.style.display='block'; setTimeout(()=>el.style.display='none',2500);}
}

async function doConnect(){
  const msg=document.getElementById('cn-msg');
  const token=document.getElementById('cn-token').value.trim();
  const account_id=document.getElementById('cn-account-id').value.trim();
  if(!token||!account_id){
    msg.textContent='✗ Rellena el token y el account ID'; msg.style.color='var(--r)'; return;
  }
  msg.textContent='Conectando...'; msg.style.color='var(--y)';
  const r=await fetch('/api/connect',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({token, account_id})
  }).then(x=>x.json()).catch(e=>({ok:false,error:'Servidor no responde.'}));
  if(r.ok){
    msg.textContent='✓ Conectado a MetaAPI'; msg.style.color='var(--g)';
    startPoll();
  } else {
    msg.textContent='✗ '+r.error; msg.style.color='var(--r)';
  }
}
async function doDisconnect(){
  await fetch('/api/disconnect',{method:'POST'});
  stopPoll();
  document.getElementById('cn-msg').textContent='Desconectado';
  document.getElementById('cn-msg').style.color='var(--t2)';
}

async function manualOpen(sig){
  const r=await fetch('/api/trade/open',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({signal:sig})
  }).then(x=>x.json());
  if(!r.ok) alert('Error: '+r.error);
}
async function closeTrade(ticket){
  await fetch('/api/trade/close',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({ticket})});
}
async function closeAll(){
  if(!confirm('¿Cerrar TODAS las posiciones?')) return;
  await fetch('/api/trade/close',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
}
async function cancelOrder(ticket){
  await fetch('/api/trade/close',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ticket})});
}
function openModify(ticket,sl,tp){
  document.getElementById('mod-ticket').value=ticket;
  document.getElementById('mod-sl').value=sl;
  document.getElementById('mod-tp').value=tp;
  document.getElementById('modal-modify').classList.add('on');
}
function closeModal(){ document.getElementById('modal-modify').classList.remove('on'); }
async function submitModify(){
  const ticket=document.getElementById('mod-ticket').value;
  const sl=parseFloat(document.getElementById('mod-sl').value);
  const tp=parseFloat(document.getElementById('mod-tp').value);
  await fetch('/api/trade/modify',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({ticket,sl,tp})});
  closeModal();
}

async function toggleBot(){
  const ep=botOn?'/api/bot/stop':'/api/bot/start';
  const r=await fetch(ep,{method:'POST'}).then(x=>x.json());
  if(r.ok){ botOn=!botOn; }
  else if(r.error) alert(r.error);
}

(async()=>{
  try{
    const st=await fetch('/api/status').then(r=>r.json());
    if(st.connected){ startPoll(); }
  }catch(e){}
  setInterval(()=>document.getElementById('tb-time').textContent=new Date().toLocaleTimeString('es'),1000);
})();
</script>
</body></html>"""

# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", 8888))
    print(f"""
╔═══════════════════════════════════════════════════════╗
║    KC + RSI · MetaAPI Trading Bot                     ║
║                                                       ║
║    Dashboard:  http://localhost:{PORT:<4}               ║
║    Presiona    Ctrl+C  para detener                   ║
╚═══════════════════════════════════════════════════════╝
""")
    # Abrir navegador (solo en local, no en Railway)
    if not os.environ.get("PORT"):
        import threading, webbrowser
        def _open():
            time.sleep(1.2)
            webbrowser.open(f"http://localhost:{PORT}")
        threading.Thread(target=_open, daemon=True).start()

    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True, use_reloader=False)
