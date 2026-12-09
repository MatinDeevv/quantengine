from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import BacktestResult


def _payload(result: BacktestResult | dict[str, Any]) -> dict[str, Any]:
    return result.to_dict() if isinstance(result, BacktestResult) else result


def render_dashboard(result: BacktestResult | dict[str, Any]) -> str:
    data = json.dumps(_payload(result), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantEngine dashboard</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;background:#101827;color:#e5edf7}}main{{max-width:1100px;margin:auto}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:.75rem}}
.card{{background:#1b2940;border-radius:.6rem;padding:1rem}}.label{{color:#93a4bf;font-size:.8rem}}
canvas{{display:block;width:100%;height:360px;background:#0a1220;border-radius:.6rem;margin-top:1rem}}
button,input{{margin:.4rem .4rem .4rem 0;padding:.45rem;border-radius:.3rem;border:1px solid #526887;background:#1b2940;color:#e5edf7}}
</style></head><body><main>
<h1>QuantEngine: <span id="strategy"></span></h1><section class="cards" id="metrics"></section>
<label>Visible history <input id="range" type="range" min="10" max="100" value="100" step="5"><span id="rangeValue">100%</span></label>
<button id="trades">Hide trades</button><canvas id="equity" width="1100" height="360"></canvas>
<script>
const DATA={{data}};
const metricBox=document.getElementById("metrics");
document.getElementById("strategy").textContent=DATA.strategy||"backtest";
for(const [key,value] of Object.entries(DATA.metrics||{{}})){{
  const card=document.createElement("div"); card.className="card";
  card.innerHTML="<div class='label'>"+key.replaceAll("_"," ")+"</div><div>"+Number(value).toFixed(4)+"</div>";
  metricBox.appendChild(card);
}}
const canvas=document.getElementById("equity"),ctx=canvas.getContext("2d");
let showTrades=true;
function draw(){{
  const pct=Number(document.getElementById("range").value);
  const all=DATA.equity_curve||[];
  const points=all.slice(Math.max(0,Math.floor(all.length*(1-pct/100))));
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(!points.length)return;
  const values=points.map(point=>point[1]),min=Math.min(...values),max=Math.max(...values),span=max-min||1;
  ctx.strokeStyle="#4fd1c5";ctx.lineWidth=2;ctx.beginPath();
  points.forEach((point,index)=>{{
    const x=index*Math.max(1,canvas.width/(points.length-1));
    const y=canvas.height-20-(point[1]-min)/span*(canvas.height-40);
    index?ctx.lineTo(x,y):ctx.moveTo(x,y);
  }});
  ctx.stroke();
  if(showTrades){{
    ctx.fillStyle="#f6ad55";
    for(const trade of DATA.trades||[]){{
      const index=points.findIndex(point=>point[0]>=trade.exit_timestamp);
      if(index>=0)ctx.fillRect(index*Math.max(1,canvas.width/(points.length-1))-2,3,5,5);
    }}
  }}
}}
document.getElementById("range").oninput=event=>{{document.getElementById("rangeValue").textContent=event.target.value+"%";draw();}};
document.getElementById("trades").onclick=()=>{{showTrades=!showTrades;document.getElementById("trades").textContent=showTrades?"Hide trades":"Show trades";draw();}};
draw();
</script></main></body></html>"""


def write_dashboard(result: BacktestResult | dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(render_dashboard(result), encoding="utf-8")
