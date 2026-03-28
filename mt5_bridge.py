"""
MT5 Bridge Server — Ejecutar en Windows con MT5 abierto
=======================================================
Expone MetaTrader 5 como una API REST (FastAPI).
El bot en Railway (Linux) llama a estos endpoints.

Uso:
    pip install MetaTrader5 fastapi uvicorn pandas numpy
    python mt5_bridge.py

Endpoints:
    GET  /health                → estado del bridge y MT5
    GET  /account               → info de la cuenta
    GET  /bars/{symbol}         → velas historicas
    GET  /tick/{symbol}         → precio actual
    GET  /positions             → posiciones abiertas
    POST /order                 → enviar orden de mercado
    POST /close/{ticket}        → cerrar posicion por ticket

Seguridad:
    Todas las peticiones deben incluir el header:
        X-Bridge-Key: <BRIDGE_KEY>
    Configura BRIDGE_KEY abajo (usa una clave larga y aleatoria).
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

# ──────────────────────────────────────────────
# CONFIGURACION DEL BRIDGE
# ──────────────────────────────────────────────
BRIDGE_CONFIG = {
    # ── Clave de autenticacion ───────────────────
    # Cambia esto por una clave secreta larga. La misma debe ir
    # en la variable de entorno BRIDGE_KEY de Railway.
    "BRIDGE_KEY":   os.getenv("BRIDGE_KEY", "cambia_esta_clave_por_una_segura_123"),

    # ── Puerto del servidor bridge ────────────────
    "HOST":         "0.0.0.0",
    "PORT":         int(os.getenv("PORT", 8000)),

    # ── Credenciales MT5 ─────────────────────────
    "MT5_LOGIN":    int(os.getenv("MT5_LOGIN",    "12345678")),
    "MT5_PASSWORD": os.getenv("MT5_PASSWORD",     "TuPasswordAqui"),
    "MT5_SERVER":   os.getenv("MT5_SERVER",       "TuBroker-Server"),
    "MT5_PATH":     os.getenv("MT5_PATH",         ""),

    # ── Opciones ─────────────────────────────────
    "MAGIC_NUMBER": int(os.getenv("MAGIC_NUMBER", "20250328")),
    "SLIPPAGE":     int(os.getenv("SLIPPAGE",     "20")),
    "LOG_REQUESTS": True,
}

# ──────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("bridge.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("MT5Bridge")

# ──────────────────────────────────────────────
# MODELOS PYDANTIC (request/response)
# ──────────────────────────────────────────────
class OrderRequest(BaseModel):
    symbol:      str
    direction:   str      # "buy" | "sell"
    lot:         float
    stop_loss:   float
    take_profit: float
    comment:     str = "SMC_BOT"

class CloseRequest(BaseModel):
    symbol:    str
    lot:       float
    direction: str    # direccion de la posicion original

class ModifySLTPRequest(BaseModel):
    symbol: str
    sl:     float
    tp:     float

# ──────────────────────────────────────────────
# APLICACION FASTAPI
# ──────────────────────────────────────────────
app = FastAPI(
    title="MT5 Bridge",
    description="Puente HTTP entre el bot en Railway y MetaTrader 5 en Windows",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# AUTENTICACION
# ──────────────────────────────────────────────
def verify_key(x_bridge_key: str = Header(...)):
    """Valida la clave de autenticacion en cada request."""
    if x_bridge_key != BRIDGE_CONFIG["BRIDGE_KEY"]:
        raise HTTPException(status_code=401, detail="Clave de bridge invalida")
    return True

# ──────────────────────────────────────────────
# ESTADO GLOBAL MT5
# ──────────────────────────────────────────────
_mt5_connected = False

def ensure_connected():
    """Verifica conexion MT5 y lanza excepcion si no esta disponible."""
    global _mt5_connected
    if not _mt5_connected or not mt5.terminal_info():
        raise HTTPException(status_code=503, detail="MT5 no conectado. Reinicia el bridge.")

def _get_filling_mode(symbol: str) -> int:
    info = mt5.symbol_info(symbol)
    if info:
        fm = info.filling_mode
        if fm & 1: return mt5.ORDER_FILLING_FOK
        if fm & 2: return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN

# ──────────────────────────────────────────────
# EVENTOS DE INICIO/PARADA
# ──────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global _mt5_connected
    if not MT5_AVAILABLE:
        log.error("MetaTrader5 no instalado. Instala con: pip install MetaTrader5")
        return

    kwargs = {
        "login":    BRIDGE_CONFIG["MT5_LOGIN"],
        "password": BRIDGE_CONFIG["MT5_PASSWORD"],
        "server":   BRIDGE_CONFIG["MT5_SERVER"],
    }
    if BRIDGE_CONFIG["MT5_PATH"]:
        kwargs["path"] = BRIDGE_CONFIG["MT5_PATH"]

    if mt5.initialize(**kwargs):
        info = mt5.account_info()
        log.info(f"MT5 conectado | Cuenta: {info.login} | Broker: {info.company}")
        log.info(f"Balance: {info.currency} {info.balance:,.2f}")
        _mt5_connected = True
    else:
        code, msg = mt5.last_error()
        log.error(f"MT5 no pudo conectar: [{code}] {msg}")
        log.error("Asegurate de que MT5 esta abierto y las credenciales son correctas")

@app.on_event("shutdown")
async def shutdown():
    if MT5_AVAILABLE and _mt5_connected:
        mt5.shutdown()
        log.info("MT5 desconectado")

# ──────────────────────────────────────────────
# ENDPOINTS
# ──────────────────────────────────────────────

@app.get("/health")
def health(auth: bool = Depends(verify_key)):
    """Estado del bridge y de la conexion MT5."""
    mt5_ok = MT5_AVAILABLE and bool(mt5.terminal_info())
    account = None
    if mt5_ok:
        info = mt5.account_info()
        if info:
            account = {
                "login":    info.login,
                "balance":  info.balance,
                "equity":   info.equity,
                "currency": info.currency,
                "broker":   info.company,
                "server":   info.server,
                "trading":  info.trade_allowed,
            }
    return {
        "status":    "ok" if mt5_ok else "mt5_disconnected",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mt5":       mt5_ok,
        "account":   account,
    }


@app.get("/account")
def get_account(auth: bool = Depends(verify_key)):
    """Informacion completa de la cuenta."""
    ensure_connected()
    info = mt5.account_info()
    if not info:
        code, msg = mt5.last_error()
        raise HTTPException(status_code=500, detail=f"account_info error [{code}]: {msg}")
    return info._asdict()


@app.get("/bars/{symbol}")
def get_bars(
    symbol:    str,
    timeframe: str = "M5",
    limit:     int = 150,
    auth: bool = Depends(verify_key),
):
    """
    Devuelve velas historicas en formato JSON.
    timeframe: M1, M5, M15, M30, H1, H4, D1
    """
    ensure_connected()
    mt5.symbol_select(symbol, True)

    tf_map = {
        "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15, "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1, "W1": mt5.TIMEFRAME_W1,
    }
    tf = tf_map.get(timeframe.upper())
    if tf is None:
        raise HTTPException(status_code=400, detail=f"Timeframe invalido: {timeframe}")

    rates = mt5.copy_rates_from_pos(symbol, tf, 0, limit)
    if rates is None or len(rates) == 0:
        code, msg = mt5.last_error()
        raise HTTPException(status_code=404, detail=f"Sin datos para {symbol} [{code}]: {msg}")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True).astype(str)
    df = df[["time", "open", "high", "low", "close", "tick_volume"]]
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    return {"symbol": symbol, "timeframe": timeframe, "bars": df.to_dict("records")}


@app.get("/tick/{symbol}")
def get_tick(symbol: str, auth: bool = Depends(verify_key)):
    """Precio actual (bid/ask) del simbolo."""
    ensure_connected()
    mt5.symbol_select(symbol, True)
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        code, msg = mt5.last_error()
        raise HTTPException(status_code=404, detail=f"Sin tick para {symbol} [{code}]: {msg}")
    return {
        "symbol":   symbol,
        "bid":      tick.bid,
        "ask":      tick.ask,
        "bid_size": 1.0,
        "ask_size": 1.0,
        "spread":   round(tick.ask - tick.bid, 6),
        "time":     datetime.fromtimestamp(tick.time, tz=timezone.utc).isoformat(),
    }


@app.get("/symbol_info/{symbol}")
def get_symbol_info(symbol: str, auth: bool = Depends(verify_key)):
    """Informacion completa del simbolo (digits, lot_step, tick_value, etc.)."""
    ensure_connected()
    mt5.symbol_select(symbol, True)
    info = mt5.symbol_info(symbol)
    if info is None:
        raise HTTPException(status_code=404, detail=f"{symbol} no disponible en este broker")
    return info._asdict()


@app.get("/positions")
def get_positions(auth: bool = Depends(verify_key)):
    """Lista todas las posiciones abiertas del bot (filtradas por magic number)."""
    ensure_connected()
    positions = mt5.positions_get()
    magic = BRIDGE_CONFIG["MAGIC_NUMBER"]
    if not positions:
        return {"positions": [], "count": 0}
    result = [p._asdict() for p in positions if p.magic == magic]
    return {"positions": result, "count": len(result)}


@app.post("/order")
def submit_order(req: OrderRequest, auth: bool = Depends(verify_key)):
    """
    Envia una orden de mercado a MT5 con SL y TP nativos.
    Body JSON:
        symbol, direction ("buy"|"sell"), lot, stop_loss, take_profit
    """
    ensure_connected()
    mt5.symbol_select(req.symbol, True)

    info = mt5.symbol_info(req.symbol)
    if not info:
        raise HTTPException(status_code=404, detail=f"{req.symbol} no disponible")

    digits     = info.digits
    order_type = mt5.ORDER_TYPE_BUY if req.direction == "buy" else mt5.ORDER_TYPE_SELL
    tick       = mt5.symbol_info_tick(req.symbol)
    if not tick:
        raise HTTPException(status_code=503, detail=f"Sin tick para {req.symbol}")

    price = tick.ask if req.direction == "buy" else tick.bid

    request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       req.symbol,
        "volume":       float(req.lot),
        "type":         order_type,
        "price":        round(price, digits),
        "sl":           round(req.stop_loss, digits),
        "tp":           round(req.take_profit, digits),
        "deviation":    BRIDGE_CONFIG["SLIPPAGE"],
        "magic":        BRIDGE_CONFIG["MAGIC_NUMBER"],
        "comment":      req.comment,
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": _get_filling_mode(req.symbol),
    }

    result = mt5.order_send(request)
    if result is None:
        code, msg = mt5.last_error()
        raise HTTPException(status_code=500, detail=f"order_send None [{code}]: {msg}")

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        raise HTTPException(
            status_code=400,
            detail=f"order_send retcode={result.retcode} | {result.comment}",
        )

    log.info(
        f"ORDEN OK [{req.symbol}] {req.direction.upper()} | "
        f"Order: {result.order} | Deal: {result.deal} | "
        f"Price: {result.price:.5f} | Vol: {result.volume}"
    )
    return {
        "ok":      True,
        "order":   result.order,
        "deal":    result.deal,
        "price":   result.price,
        "volume":  result.volume,
        "comment": result.comment,
        "retcode": result.retcode,
    }


@app.post("/close/{ticket}")
def close_position(ticket: int, req: CloseRequest, auth: bool = Depends(verify_key)):
    """Cierra una posicion abierta por su ticket."""
    ensure_connected()
    mt5.symbol_select(req.symbol, True)

    info = mt5.symbol_info(req.symbol)
    if not info:
        raise HTTPException(status_code=404, detail=f"{req.symbol} no disponible")

    digits     = info.digits
    close_type = mt5.ORDER_TYPE_SELL if req.direction == "buy" else mt5.ORDER_TYPE_BUY
    tick       = mt5.symbol_info_tick(req.symbol)
    if not tick:
        raise HTTPException(status_code=503, detail=f"Sin tick para {req.symbol}")

    price = tick.bid if req.direction == "buy" else tick.ask

    request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       req.symbol,
        "volume":       float(req.lot),
        "type":         close_type,
        "position":     ticket,
        "price":        round(price, digits),
        "deviation":    BRIDGE_CONFIG["SLIPPAGE"],
        "magic":        BRIDGE_CONFIG["MAGIC_NUMBER"],
        "comment":      "SMC_BOT_CLOSE",
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": _get_filling_mode(req.symbol),
    }

    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        code = result.retcode if result else -1
        msg  = result.comment if result else "None"
        raise HTTPException(status_code=400, detail=f"close error retcode={code}: {msg}")

    log.info(f"CERRADA posicion ticket={ticket} [{req.symbol}]")
    return {"ok": True, "order": result.order, "deal": result.deal}


@app.post("/modify/{ticket}")
def modify_sltp(ticket: int, req: ModifySLTPRequest, auth: bool = Depends(verify_key)):
    """Modifica el SL y TP de una posicion abierta."""
    ensure_connected()
    info = mt5.symbol_info(req.symbol)
    digits = info.digits if info else 5
    request = {
        "action":   mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol":   req.symbol,
        "sl":       round(req.sl, digits),
        "tp":       round(req.tp, digits),
        "magic":    BRIDGE_CONFIG["MAGIC_NUMBER"],
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        code = result.retcode if result else -1
        raise HTTPException(status_code=400, detail=f"modify error retcode={code}")
    return {"ok": True}


# ──────────────────────────────────────────────
# INICIO
# ──────────────────────────────────────────────
if __name__ == "__main__":
    log.info("=" * 60)
    log.info("MT5 Bridge Server arrancando...")
    log.info(f"Puerto: {BRIDGE_CONFIG['PORT']}")
    log.info(f"Clave: {'*' * len(BRIDGE_CONFIG['BRIDGE_KEY'])}")
    log.info("Endpoints disponibles en http://localhost:8000/docs")
    log.info("=" * 60)

    uvicorn.run(
        "mt5_bridge:app",
        host=BRIDGE_CONFIG["HOST"],
        port=BRIDGE_CONFIG["PORT"],
        reload=False,
        log_level="info",
    )
