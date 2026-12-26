"""Operator-pinned quotes. Integer accounting, no price lookup during a model call."""
from datetime import date,datetime,timezone
import hashlib
from pathlib import Path

from ...codec import name, one,parse,require
from ..policy import Backend,FLASH_OUTPUT,FLASH_LONG,PAIRED_OUTPUT
from ... import meter
from .deep_wire import HOST,ROUTE,MODELS

TITLE="9af20c0204afdcfb4a05576f68ed9194443ee9843a2aff5360152d24d4d8d103"


def catalog(*,today=None):
    raw=(Path(__file__).resolve().parents[3]/"migration/deepseek-catalog.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest()==TITLE,"quote_changed")
    info=parse(raw)
    require(info["host"]==HOST and info["route"]==ROUTE,"unknown_host")
    if today is not None:
        age=(today-date.fromisoformat(info["checked_utc"])).days
        require(0<=age<7,"refresh_provider_quote")
    return info


def quoted(model,mode,limit,*,currency="CNY",cap,buffer_seconds=600,max_input=65536,
           max_output=4096,live=False):
    q=catalog(today=datetime.now(timezone.utc).date() if live else None)
    rates=q["rates"][one(currency,q["rates"])][one(model,MODELS)]
    cached,incoming,outgoing=map(max,zip(*rates))
    return Backend("deepseek",model,mode,limit,("synthetic",),
        roles=("monolith",),max_input=max_input,max_output=max_output,buffer_seconds=buffer_seconds,
        context_window=1000000,tariff=name(currency+".peak."+TITLE),cache_price=cached,
        input_price=incoming,output_price=outgoing,cost_cap=cap)


def estimates(model,meter,currency="CNY"):
    """Bounds at the published rates, not actual payments or credits."""
    rates=catalog()["rates"][currency][model]
    if not meter or not {"in_tok","out_tok","cached","uncached"}<=meter.keys():
        return None
    return [(meter["cached"]*hit+meter["uncached"]*miss+meter["out_tok"]*out+999999)//1000000
            for hit,miss,out in rates]

def companion(calls,purpose,*,live=False,money=False,extended=False,output=FLASH_OUTPUT,target=None):
    """The paired route uses one published peak CNY quote, including cache misses."""
    from dataclasses import replace
    from ..policy import FLASH_MAX, FLASH_MICRO, PAIRED, EXTENDED_MICRO
    from ..policy import window
    require(not extended or money,"combined_budget")
    require(type(output) is int and (output==FLASH_OUTPUT or extended and
            (output==FLASH_LONG or output==PAIRED_OUTPUT and target==meter.TARGET)),
            "extended_flash_scope")
    profile=quoted("deepseek-flash","tools",calls if money else min(calls,FLASH_MAX),
                   cap=EXTENDED_MICRO if extended else FLASH_MICRO,buffer_seconds=450,live=live,
                   max_output=output)
    if target is not None:
        profile=window(profile,target)
    if one(purpose,("private","synthetic"))=="private":
        profile=replace(profile,domains=PAIRED)
    require(profile.price(profile.max_input,profile.max_output)*(1 if money else profile.limit)<=profile.cost_cap,
            "peak_ceiling")
    return profile
