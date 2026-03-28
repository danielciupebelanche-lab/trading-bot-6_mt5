"""
SMC Bot MT5 — Version Railway (Linux/Nube)
==========================================
Misma estrategia SMC exacta que bot_mt5.py, pero ejecuta las
ordenes llamando al mt5_bridge.py via HTTP en vez de hacerlo
directamente con la libreria MetaTrader5 (que solo corre en Windows).

Variables de entorno requeridas en Railway:
    BRIDGE_URL   → URL del bridge: https://xxxx.ngrok.io  o  http://tu-vps-ip:8000
    BRIDGE_KEY   → Clave de autenticacion (la misma que en mt5_bridge.py)

Variables opcionales:
    SCAN_INTERVAL       → segundos entre ciclos (default: 60)
    MAX_TRADES_PER_DAY  → limite diario (default: 50)
    MIN_CONFIDENCE      → confianza minima 0-1 (default: 0.5)
    LOG_LEVEL           → DEBUG|INFO|WARNING (default: INFO)

Despliegue:
    1. Sube este archivo + requirements_railway.txt + Procfile a GitHub
    2. Railway → New Project → Deploy from GitHub
    3. Añade las variables de entorno BRIDGE_URL y BRIDGE_KEY
"""

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from functools import wraps

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ──────────────────────────────────────────────
# CONFIGURACION — via variables de entorno
# ──────────────────────────────────────────────
CONFIG = {
    # ── Bridge (OBLIGATORIO) ─────────────────────
    "BRIDGE_URL": os.getenv("BRIDGE_URL", "http://localhost:8000"),
    "BRIDGE_KEY": os.getenv("BRIDGE_KEY", "cambia_esta_clave_por_una_segura_123"),

    # ── Simbolos ─────────────────────────────────
    # Pueden sobreescribirse con variable de entorno SYMBOLS (separados por coma)
    "SYMBOLS": os.getenv("SYMBOLS", "BTCUSD,ETHUSD,LTCUSD,XRPUSD,XAUUSD,EURUSD").split(","),

    # ── Timeframe ────────────────────────────────
    "TIMEFRAME": os.getenv("TIMEFRAME", "M5"),

    # ── Gestion de capital ───────────────────────
    "LOT_MODE":    os.getenv("LOT_MODE", "risk"),   # "fixed" | "risk"
    "FIXED_LOT":   float(os.getenv("FIXED_LOT", "0.01")),
    "RISK_PCT":    float(os.getenv("RISK_PCT", "0.001")),   # 0.1%
    "MIN_LOT":     float(os.getenv("MIN_LOT", "0.01")),
    "MAX_LOT":     float(os.getenv("MAX_LOT", "10.0")),

    # ── Estrategia SMC ────────────────────────────
    "EMA_FAST":               int(os.getenv("EMA_FAST", "9")),
    "EMA_SLOW":               int(os.getenv("EMA_SLOW", "21")),
    "OB_IMBALANCE_THRESHOLD": float(os.getenv("OB_IMBALANCE_THRESHOLD", "1.5")),
    "FVG_MIN_SIZE_PCT":       float(os.getenv("FVG_MIN_SIZE_PCT", "0.001")),
    "LIQUIDITY_LOOKBACK":     int(os.getenv("LIQUIDITY_LOOKBACK", "20")),
    "ATR_PERIOD":             int(os.getenv("ATR_PERIOD", "14")),
    "ATR_MULTIPLIER":         float(os.getenv("ATR_MULTIPLIER", "1.5")),
    "REWARD_RATIO":           float(os.getenv("REWARD_RATIO", "2.5")),
    "MIN_CONFIDENCE":         float(os.getenv("MIN_CONFIDENCE", "0.5")),

    # ── Bot ───────────────────────────────────────
    "SCAN_INTERVAL":      int(os.getenv("SCAN_INTERVAL", "60")),
    "MAX_TRADES_PER_DAY": int(os.getenv("MAX_TRADES_PER_DAY", "50")),
    "MAX_OPEN_POSITIONS": int(os.getenv("MAX_OPEN_POSITIONS", "20")),
    "MAX_WORKERS":        int(os.getenv("MAX_WORKERS", "4")),
    "BARS_LIMIT":         int(os.getenv("BARS_LIMIT", "150")),
    "CACHE_TTL_SECONDS":  int(os.getenv("CACHE_TTL_SECONDS", "45")),
    "REQUEST_TIMEOUT":    int(os.getenv("REQUEST_TIMEOUT", "20")),
    "REQUEST_RETRIES":    int(os.getenv("REQUEST_RETRIES", "3")),
    "SYMBOL_DELAY":       float(os.getenv("SYMBOL_DELAY", "0.1")),
    "BRIDGE_RETRY_WAIT":  float(os.getenv("BRIDGE_RETRY_WAIT", "30")),
}

# ──────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────
log_level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
logging.basicConfig(
    level=log_level,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],   # Railway captura stdout
)
log = logging.getLogger("SMCMT5Railway")


# ──────────────────────────────────────────────
# DECORADOR RETRY (identico al bot Alpaca)
# ──────────────────────────────────────────────
def retry(max_attempts: int = 3, backoff: float = 0.5, exceptions=(Exception,)):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_attempts:
                        raise
                    wait = backoff * (2 ** (attempt - 1))
                    log.debug(f"Reintento {attempt}/{max_attempts} [{fn.__name__}]: {e} — {wait:.1f}s")
                    time.sleep(wait)
        return wrapper
    return decorator


# ──────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────
@dataclass
class FVG:
    direction: str
    top: float
    bottom: float
    candle_idx: int
    filled: bool = False


@dataclass
class Signal:
    symbol: str
    direction: str
    entry: float
    stop_loss: float
    take_profit: float
    reason: str
    confidence: float
    lot: float = 0.01
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ──────────────────────────────────────────────
# CACHE THREAD-SAFE CON TTL (identica al bot Alpaca)
# ──────────────────────────────────────────────
class TTLCache:
    def __init__(self, ttl: float = 45):
        self._store: dict[str, tuple] = {}
        self._ttl  = ttl
        self._lock = threading.RLock()

    def get(self, key: str):
        with self._lock:
            if key in self._store:
                value, ts = self._store[key]
                if time.time() - ts < self._ttl:
                    return value
                del self._store[key]
            return None

    def set(self, key: str, value):
        with self._lock:
            self._store[key] = (value, time.time())

    def invalidate(self, key: str):
        with self._lock:
            self._store.pop(key, None)

    def clear(self):
        with self._lock:
            self._store.clear()


# ──────────────────────────────────────────────
# CLIENTE HTTP DEL BRIDGE
# Equivalente a AlpacaAPI pero llamando al bridge en vez de a Alpaca
# ──────────────────────────────────────────────
def _build_session() -> requests.Session:
    session = requests.Session()
    retry_cfg = Retry(
        total=CONFIG["REQUEST_RETRIES"],
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry_cfg, pool_connections=10, pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://",  adapter)
    session.headers.update({"X-Bridge-Key": CONFIG["BRIDGE_KEY"]})
    return session


class BridgeClient:
    """
    Cliente HTTP para el mt5_bridge.py.
    Misma interfaz que MT5API en bot_mt5.py — la estrategia no nota la diferencia.
    Thread-safe con los mismos patrones de cache y locking.
    """

    def __init__(self):
        self._session     = _build_session()
        self._base        = CONFIG["BRIDGE_URL"].rstrip("/")
        self._cache       = TTLCache(ttl=CONFIG["CACHE_TTL_SECONDS"])
        self._state_lock  = threading.Lock()
        self._open_positions: set[str] = set()
        self._positions_loaded = 0.0
        self._account_cache: Optional[dict] = None
        self._magic = 20250328   # debe coincidir con el bridge

    # ── HTTP helpers ─────────────────────────────
    def _get(self, path: str, params: dict = None) -> dict:
        r = self._session.get(
            f"{self._base}{path}",
            params=params,
            timeout=CONFIG["REQUEST_TIMEOUT"],
        )
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body: dict) -> dict:
        r = self._session.post(
            f"{self._base}{path}",
            json=body,
            timeout=CONFIG["REQUEST_TIMEOUT"],
        )
        r.raise_for_status()
        return r.json()

    # ── Health check ──────────────────────────────
    def check_bridge(self) -> bool:
        """Verifica que el bridge esta accesible y MT5 conectado."""
        try:
            data = self._get("/health")
            mt5_ok = data.get("mt5", False)
            if not mt5_ok:
                log.warning("Bridge accesible pero MT5 desconectado en Windows")
            return mt5_ok
        except Exception as e:
            log.error(f"Bridge no accesible en {self._base}: {e}")
            return False

    def is_trading_allowed(self) -> bool:
        try:
            data = self._get("/health")
            account = data.get("account") or {}
            return bool(account.get("trading", False))
        except Exception:
            return False

    # ── Cuenta ───────────────────────────────────
    @retry(max_attempts=3, backoff=0.5, exceptions=(requests.RequestException,))
    def get_account(self) -> dict:
        cached = self._cache.get("account")
        if cached is not None:
            return cached
        data = self._get("/account")
        self._cache.set("account", data)
        return data

    def get_balance(self) -> float:
        return float(self.get_account().get("balance", 0))

    def get_equity(self) -> float:
        try:
            data = self._get("/health")
            return float((data.get("account") or {}).get("equity", 0))
        except Exception:
            return self.get_balance()

    # ── Simbolo info ──────────────────────────────
    @retry(max_attempts=2, backoff=0.5, exceptions=(requests.RequestException,))
    def get_symbol_info(self, symbol: str) -> Optional[dict]:
        cached = self._cache.get(f"sym_{symbol}")
        if cached is not None:
            return cached
        try:
            data = self._get(f"/symbol_info/{symbol}")
            self._cache.set(f"sym_{symbol}", data)
            return data
        except requests.HTTPError as e:
            if e.response.status_code == 404:
                return None
            raise

    # ── Bars ─────────────────────────────────────
    @retry(max_attempts=3, backoff=0.5, exceptions=(requests.RequestException,))
    def get_bars(self, symbol: str, limit: int = 150) -> pd.DataFrame:
        cache_key = f"bars_{symbol}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            data = self._get(f"/bars/{symbol}", params={
                "timeframe": CONFIG["TIMEFRAME"],
                "limit":     limit,
            })
            bars = data.get("bars", [])
            if not bars:
                return pd.DataFrame()
            df = pd.DataFrame(bars)
            df["time"] = pd.to_datetime(df["time"], utc=True)
            df.set_index("time", inplace=True)
            df = df[["open", "high", "low", "close", "volume"]].astype(float)
            self._cache.set(cache_key, df)
            return df
        except requests.HTTPError as e:
            if e.response.status_code == 404:
                return pd.DataFrame()
            raise

    # ── Tick ─────────────────────────────────────
    @retry(max_attempts=3, backoff=0.5, exceptions=(requests.RequestException,))
    def get_tick(self, symbol: str) -> Optional[dict]:
        cache_key = f"tick_{symbol}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            data = self._get(f"/tick/{symbol}")
            self._cache.set(cache_key, data)
            return data
        except requests.HTTPError as e:
            if e.response.status_code == 404:
                return None
            raise

    # ── Posiciones (double-checked locking) ───────
    def _refresh_positions(self):
        now = time.time()
        if now - self._positions_loaded < CONFIG["CACHE_TTL_SECONDS"]:
            return
        with self._state_lock:
            if now - self._positions_loaded < CONFIG["CACHE_TTL_SECONDS"]:
                return
            try:
                data = self._get("/positions")
                positions = data.get("positions", [])
                new_set = {p["symbol"] for p in positions}
                self._open_positions   = new_set
                self._positions_loaded = time.time()
            except Exception as e:
                log.warning(f"_refresh_positions error: {e}")

    def force_refresh_positions(self):
        with self._state_lock:
            self._positions_loaded = 0.0
        self._cache.invalidate("account")

    def already_in_position(self, symbol: str) -> bool:
        self._refresh_positions()
        with self._state_lock:
            return symbol in self._open_positions

    def count_open_positions(self) -> int:
        self._refresh_positions()
        with self._state_lock:
            return len(self._open_positions)

    # ── Calculo de lote ───────────────────────────
    def calculate_lot(self, symbol: str, sl_distance: float) -> float:
        if CONFIG["LOT_MODE"] == "fixed":
            return CONFIG["FIXED_LOT"]
        info = self.get_symbol_info(symbol)
        if not info:
            return CONFIG["MIN_LOT"]
        balance    = self.get_balance()
        risk_usd   = balance * CONFIG["RISK_PCT"]
        tick_value = info.get("trade_tick_value", 0)
        tick_size  = info.get("trade_tick_size", 0)
        if tick_value <= 0 or tick_size <= 0 or sl_distance <= 0:
            return CONFIG["MIN_LOT"]
        risk_per_lot = (sl_distance / tick_size) * tick_value
        if risk_per_lot <= 0:
            return CONFIG["MIN_LOT"]
        lot = risk_usd / risk_per_lot
        lot = round(max(min(lot, CONFIG["MAX_LOT"]), CONFIG["MIN_LOT"]), 2)
        vol_step = info.get("volume_step", 0.01)
        if vol_step > 0:
            lot = round(round(lot / vol_step) * vol_step, 8)
        return lot

    # ── Validar SL/TP ────────────────────────────
    def validate_sl_tp(self, symbol: str, direction: str, sl: float, tp: float) -> bool:
        info = self.get_symbol_info(symbol)
        if not info:
            return True
        stops_level = info.get("trade_stops_level", 0)
        point       = info.get("point", 0.00001)
        min_dist    = stops_level * point
        tick        = self.get_tick(symbol)
        if not tick:
            return True
        current = tick["ask"] if direction == "buy" else tick["bid"]
        if direction == "buy":
            sl_ok = (current - sl) >= min_dist
            tp_ok = (tp - current) >= min_dist
        else:
            sl_ok = (sl - current) >= min_dist
            tp_ok = (current - tp) >= min_dist
        if not sl_ok:
            log.warning(f"{symbol}: SL demasiado cercano al precio")
        if not tp_ok:
            log.warning(f"{symbol}: TP demasiado cercano al precio")
        return sl_ok and tp_ok

    # ── Enviar orden via bridge ───────────────────
    @retry(max_attempts=3, backoff=0.5, exceptions=(requests.RequestException,))
    def submit_order(
        self,
        symbol:      str,
        direction:   str,
        lot:         float,
        stop_loss:   float,
        take_profit: float,
    ) -> dict:
        result = self._post("/order", {
            "symbol":      symbol,
            "direction":   direction,
            "lot":         lot,
            "stop_loss":   stop_loss,
            "take_profit": take_profit,
            "comment":     "SMC_RAILWAY",
        })
        self.force_refresh_positions()
        return result

    # ── Cerrar posicion via bridge ────────────────
    def close_position(self, ticket: int, symbol: str, lot: float, direction: str) -> bool:
        try:
            self._post(f"/close/{ticket}", {
                "symbol":    symbol,
                "lot":       lot,
                "direction": direction,
            })
            self.force_refresh_positions()
            return True
        except Exception as e:
            log.error(f"close_position ticket={ticket}: {e}")
            return False

    def is_market_open(self, symbol: str) -> bool:
        info = self.get_symbol_info(symbol)
        if not info:
            return False
        return info.get("trade_mode", 0) == 4


# ──────────────────────────────────────────────
# ESTRATEGIA SMC — 100% identica al bot Alpaca/MT5
# ──────────────────────────────────────────────
class SMCStrategy:

    def detect_fvgs(self, df: pd.DataFrame) -> list[FVG]:
        fvgs     = []
        min_size = CONFIG["FVG_MIN_SIZE_PCT"]
        highs    = df["high"].values
        lows     = df["low"].values
        n        = len(df)
        for i in range(1, n - 1):
            prev_h = highs[i - 1]
            prev_l = lows[i - 1]
            nxt_h  = highs[i + 1]
            nxt_l  = lows[i + 1]
            if nxt_l > prev_h:
                size = (nxt_l - prev_h) / prev_h
                if size >= min_size:
                    fvgs.append(FVG("bullish", top=nxt_l, bottom=prev_h, candle_idx=i))
            if nxt_h < prev_l:
                size = (prev_l - nxt_h) / prev_l
                if size >= min_size:
                    fvgs.append(FVG("bearish", top=prev_l, bottom=nxt_h, candle_idx=i))
        return fvgs

    def detect_trend(self, df: pd.DataFrame) -> str:
        ema_fast = df["close"].ewm(span=CONFIG["EMA_FAST"], adjust=False).mean()
        ema_slow = df["close"].ewm(span=CONFIG["EMA_SLOW"], adjust=False).mean()
        if ema_fast.iloc[-1] > ema_slow.iloc[-1]:
            return "bullish"
        if ema_fast.iloc[-1] < ema_slow.iloc[-1]:
            return "bearish"
        return "neutral"

    def detect_liquidity_sweep(self, df: pd.DataFrame) -> Optional[str]:
        lookback = CONFIG["LIQUIDITY_LOOKBACK"]
        if len(df) < lookback + 2:
            return None
        window     = df.iloc[-lookback - 2:-2]
        last, prev = df.iloc[-1], df.iloc[-2]
        swing_high = float(window["high"].max())
        swing_low  = float(window["low"].min())
        if prev["high"] > swing_high and last["close"] < swing_high:
            return "bearish_sweep"
        if prev["low"] < swing_low and last["close"] > swing_low:
            return "bullish_sweep"
        return None

    def analyze_orderbook(self, tick: dict) -> dict:
        bid_sz = tick.get("bid_size", 1) or 1
        ask_sz = tick.get("ask_size", 1) or 1
        ratio  = bid_sz / ask_sz
        thr    = CONFIG["OB_IMBALANCE_THRESHOLD"]
        if ratio >= thr:
            return {"ratio": ratio, "pressure": "buying"}
        if ratio <= 1 / thr:
            return {"ratio": ratio, "pressure": "selling"}
        return {"ratio": ratio, "pressure": "neutral"}

    def compute_atr(self, df: pd.DataFrame) -> float:
        close_prev = df["close"].shift(1)
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - close_prev).abs(),
            (df["low"]  - close_prev).abs(),
        ], axis=1).max(axis=1)
        return float(tr.ewm(span=CONFIG["ATR_PERIOD"], adjust=False).mean().iloc[-1])

    def generate_signal(self, symbol: str, df: pd.DataFrame, tick: dict) -> Optional[Signal]:
        if df.empty or len(df) < 30:
            return None
        trend       = self.detect_trend(df)
        fvgs        = self.detect_fvgs(df)
        sweep       = self.detect_liquidity_sweep(df)
        ob_analysis = self.analyze_orderbook(tick)
        atr         = self.compute_atr(df)
        price       = float(df["close"].iloc[-1])
        sl_dist     = atr * CONFIG["ATR_MULTIPLIER"]

        long_s, long_r = 0, []
        if trend == "bullish":
            long_s += 1; long_r.append("EMA bullish")
        for fvg in [f for f in fvgs[-10:] if f.direction == "bullish"]:
            if fvg.bottom <= price <= fvg.top * 1.002:
                long_s += 1; long_r.append(f"FVG bull [{fvg.bottom:.5f}-{fvg.top:.5f}]"); break
        if ob_analysis["pressure"] == "buying":
            long_s += 1; long_r.append(f"OB buy ({ob_analysis['ratio']:.2f}x)")
        if sweep == "bullish_sweep":
            long_s += 1; long_r.append("Bullish sweep")

        short_s, short_r = 0, []
        if trend == "bearish":
            short_s += 1; short_r.append("EMA bearish")
        for fvg in [f for f in fvgs[-10:] if f.direction == "bearish"]:
            if fvg.bottom * 0.998 <= price <= fvg.top:
                short_s += 1; short_r.append(f"FVG bear [{fvg.bottom:.5f}-{fvg.top:.5f}]"); break
        if ob_analysis["pressure"] == "selling":
            short_s += 1; short_r.append(f"OB sell ({ob_analysis['ratio']:.2f}x)")
        if sweep == "bearish_sweep":
            short_s += 1; short_r.append("Bearish sweep")

        if long_s >= 2 and long_s > short_s:
            confidence = min(long_s / 4, 1.0)
            if confidence < CONFIG["MIN_CONFIDENCE"]:
                return None
            return Signal(symbol, "buy", price, price - sl_dist,
                          price + sl_dist * CONFIG["REWARD_RATIO"],
                          " | ".join(long_r), confidence)

        if short_s >= 2 and short_s > long_s:
            confidence = min(short_s / 4, 1.0)
            if confidence < CONFIG["MIN_CONFIDENCE"]:
                return None
            return Signal(symbol, "sell", price, price + sl_dist,
                          price - sl_dist * CONFIG["REWARD_RATIO"],
                          " | ".join(short_r), confidence)
        return None


# ──────────────────────────────────────────────
# GESTION DE RIESGO
# ──────────────────────────────────────────────
class RiskManager:
    def __init__(self, bridge: BridgeClient):
        self.bridge = bridge

    def can_trade(self, trades_today: int) -> bool:
        if trades_today >= CONFIG["MAX_TRADES_PER_DAY"]:
            return False
        if self.bridge.count_open_positions() >= CONFIG["MAX_OPEN_POSITIONS"]:
            return False
        if not self.bridge.is_trading_allowed():
            log.warning("Trading algoritmico deshabilitado en MT5")
            return False
        return True


# ──────────────────────────────────────────────
# BOT PRINCIPAL — Railway Edition
# ──────────────────────────────────────────────
class TradingBot:

    def __init__(self):
        self.bridge       = BridgeClient()
        self.strategy     = SMCStrategy()
        self.risk         = RiskManager(self.bridge)
        self.trades_today = 0
        self._last_day: Optional[object] = None
        self._trade_lock  = threading.Lock()

    def start(self):
        log.info("=" * 65)
        log.info("SMC MT5 Bot — Railway Edition — iniciando")
        log.info(f"Bridge: {CONFIG['BRIDGE_URL']}")
        log.info(f"Simbolos: {CONFIG['SYMBOLS']}")
        log.info(f"TF: {CONFIG['TIMEFRAME']} | Workers: {CONFIG['MAX_WORKERS']}")
        log.info(f"Riesgo: {CONFIG['RISK_PCT']*100:.2f}% por trade | Modo lote: {CONFIG['LOT_MODE']}")
        log.info("=" * 65)

        # Esperar a que el bridge este listo
        self._wait_for_bridge()

        # Validar simbolos disponibles
        ok_symbols = []
        for sym in CONFIG["SYMBOLS"]:
            info = self.bridge.get_symbol_info(sym)
            if info:
                ok_symbols.append(sym)
                log.info(f"  [OK] {sym}")
            else:
                log.warning(f"  [--] {sym}: no disponible en este broker")
        CONFIG["SYMBOLS"] = ok_symbols

        if not ok_symbols:
            log.error("Ningun simbolo disponible. Revisa CONFIG['SYMBOLS'].")
            return

        try:
            self._run_loop()
        except KeyboardInterrupt:
            log.info("Bot detenido (Ctrl+C)")

    def _wait_for_bridge(self):
        """Espera hasta que el bridge este accesible y MT5 conectado."""
        attempt = 0
        while True:
            attempt += 1
            log.info(f"Conectando al bridge (intento {attempt})...")
            if self.bridge.check_bridge():
                log.info("Bridge OK — MT5 conectado en Windows")
                return
            wait = min(CONFIG["BRIDGE_RETRY_WAIT"] * attempt, 300)
            log.warning(f"Bridge no disponible. Reintentando en {wait:.0f}s...")
            time.sleep(wait)

    def _run_loop(self):
        while True:
            try:
                now = datetime.now(timezone.utc)
                if self._last_day != now.date():
                    with self._trade_lock:
                        self.trades_today = 0
                    self._last_day = now.date()
                    log.info("Nuevo dia — contador reseteado")

                # Verificar bridge sigue activo
                if not self.bridge.check_bridge():
                    log.warning("Bridge caido — esperando reconexion...")
                    self._wait_for_bridge()
                    continue

                if not self.risk.can_trade(self.trades_today):
                    n_pos = self.bridge.count_open_positions()
                    log.info(
                        f"Sin trading | trades={self.trades_today}/{CONFIG['MAX_TRADES_PER_DAY']} | "
                        f"pos={n_pos}/{CONFIG['MAX_OPEN_POSITIONS']}"
                    )
                    time.sleep(CONFIG["SCAN_INTERVAL"])
                    continue

                self._scan_parallel()
                time.sleep(CONFIG["SCAN_INTERVAL"])

            except Exception as e:
                log.error(f"Error en loop: {e}", exc_info=True)
                time.sleep(30)

    def _scan_parallel(self):
        balance = self.bridge.get_balance()
        equity  = self.bridge.get_equity()
        self.bridge.force_refresh_positions()
        n_pos   = self.bridge.count_open_positions()

        log.info(
            f"Scan | Balance: {balance:,.2f} | Equity: {equity:,.2f} | "
            f"Pos: {n_pos} | Trades hoy: {self.trades_today}"
        )

        signals_found: list[Signal] = []

        with ThreadPoolExecutor(max_workers=CONFIG["MAX_WORKERS"]) as executor:
            futures = {
                executor.submit(self._evaluate_symbol, sym): sym
                for sym in CONFIG["SYMBOLS"]
            }
            for future in as_completed(futures):
                sym = futures[future]
                try:
                    sig = future.result()
                    if sig:
                        signals_found.append(sig)
                except Exception as e:
                    log.warning(f"Error evaluando {sym}: {e}")

        for signal in sorted(signals_found, key=lambda s: s.confidence, reverse=True):
            with self._trade_lock:
                can = self.risk.can_trade(self.trades_today)
            if can:
                self._execute_signal(signal)

    def _evaluate_symbol(self, symbol: str) -> Optional[Signal]:
        if not self.bridge.is_market_open(symbol):
            log.debug(f"{symbol}: mercado cerrado")
            return None
        if self.bridge.already_in_position(symbol):
            log.debug(f"{symbol}: posicion ya abierta")
            return None

        df   = self.bridge.get_bars(symbol, limit=CONFIG["BARS_LIMIT"])
        tick = self.bridge.get_tick(symbol)

        if df.empty:
            log.warning(f"{symbol}: sin datos de barras")
            return None
        if tick is None:
            log.warning(f"{symbol}: sin tick")
            return None

        time.sleep(CONFIG["SYMBOL_DELAY"])
        return self.strategy.generate_signal(symbol, df, tick)

    def _execute_signal(self, signal: Signal):
        if self.bridge.already_in_position(signal.symbol):
            return

        if not self.bridge.validate_sl_tp(
            signal.symbol, signal.direction, signal.stop_loss, signal.take_profit
        ):
            log.warning(f"[{signal.symbol}] SL/TP invalido — señal descartada")
            return

        sl_distance = abs(signal.entry - signal.stop_loss)
        lot = self.bridge.calculate_lot(signal.symbol, sl_distance)
        signal.lot = lot

        log.info(
            f"SENAL [{signal.symbol}] {signal.direction.upper()} "
            f"@ {signal.entry:.5f} | SL: {signal.stop_loss:.5f} | "
            f"TP: {signal.take_profit:.5f} | Lot: {lot} | "
            f"Conf: {signal.confidence:.0%} | {signal.reason}"
        )

        try:
            result = self.bridge.submit_order(
                symbol      = signal.symbol,
                direction   = signal.direction,
                lot         = lot,
                stop_loss   = signal.stop_loss,
                take_profit = signal.take_profit,
            )
            with self._trade_lock:
                self.trades_today += 1
            log.info(
                f"ORDEN OK [{signal.symbol}] {signal.direction.upper()} | "
                f"Order: {result.get('order')} | Deal: {result.get('deal')} | "
                f"Price: {result.get('price', 0):.5f}"
            )
            self._log_trade(signal, result)
        except requests.HTTPError as e:
            body = e.response.text if e.response is not None else "sin cuerpo"
            log.error(f"HTTP {e.response.status_code} [{signal.symbol}]: {body}")
        except Exception as e:
            log.error(f"Orden fallida [{signal.symbol}]: {e}")

    def _log_trade(self, signal: Signal, result: dict):
        entry = {
            "timestamp":  signal.timestamp.isoformat(),
            "symbol":     signal.symbol,
            "direction":  signal.direction,
            "entry":      signal.entry,
            "stop_loss":  signal.stop_loss,
            "take_profit":signal.take_profit,
            "lot":        signal.lot,
            "reason":     signal.reason,
            "confidence": signal.confidence,
            "order_id":   result.get("order"),
            "deal_id":    result.get("deal"),
            "fill_price": result.get("price"),
            "bridge_url": CONFIG["BRIDGE_URL"],
        }
        # En Railway el sistema de archivos no es persistente;
        # imprimir en stdout como JSON estructurado para Railway Logs
        log.info(f"TRADE_LOG: {json.dumps(entry)}")


# ──────────────────────────────────────────────
# INICIO
# ──────────────────────────────────────────────
if __name__ == "__main__":
    bot = TradingBot()
    bot.start()
