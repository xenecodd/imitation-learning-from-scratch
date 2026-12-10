"""Evaluate Mini-VLA on unseen 3-object scenes and render an interactive HTML viewer
with a special 'Same Map, 3 Different Commands' showcase + per-object success breakdown.
"""

from __future__ import annotations

import base64
import io
import json
import os
import numpy as np
import torch
from torch import nn
from PIL import Image

from sim_vla import OBJECTS, Nav2DVLAEnv
from generate_vla_data import tokenize


def _find_first_linear(module: nn.Module) -> nn.Linear | None:
    if isinstance(module, nn.Linear):
        return module
    for m in module.modules():
        if isinstance(m, nn.Linear):
            return m
    return None


def _top_channel_indices(model: nn.Module, num_channels: int, top_k: int = 12) -> list[int]:
    fc = getattr(model, "fc", None)
    linear = _find_first_linear(fc) if fc is not None else None
    if linear is None or linear.weight.shape[1] < num_channels * 2:
        return list(range(min(top_k, num_channels)))
    w = linear.weight.detach().abs().mean(dim=0)[: num_channels * 2]
    importance = w[:num_channels] + w[num_channels:]
    return torch.topk(importance, k=min(top_k, num_channels)).indices.cpu().tolist()


def _encode_png_b64(chw_uint8: np.ndarray) -> str:
    hwc = np.transpose(chw_uint8, (1, 2, 0))
    buf = io.BytesIO()
    Image.fromarray(hwc).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _run_single_episode(
    model: nn.Module,
    env: Nav2DVLAEnv,
    vocab: dict[str, int],
    device: torch.device | str,
    obs: np.ndarray,
    command: str,
    max_steps: int,
    record: bool,
    top_k_points: int,
    captured: dict[str, torch.Tensor],
) -> tuple[bool, float, list[dict]]:
    tok = torch.tensor([tokenize(command, vocab)], dtype=torch.long, device=device)
    frames: list[dict] = []
    trail: list[list[float]] = []

    for _ in range(max_steps):
        exp_lin, exp_ang = env.expert_action()
        x = torch.from_numpy(obs.copy()).float().unsqueeze(0).to(device) / 255.0
        pred = model(x, tok)[0].cpu().numpy()
        pred_lin, pred_ang = float(pred[0]), float(pred[1])

        if record:
            pts = []
            if "ssm" in captured and captured["ssm"].ndim == 2:
                vec = captured["ssm"][0]
                c_dim = vec.shape[0] // 2
                for ch in _top_channel_indices(model, c_dim, top_k=top_k_points):
                    pts.append([round(float(vec[ch]), 3), round(float(vec[c_dim + ch]), 3), int(ch)])
            trail.append([round(env.rx, 3), round(env.ry, 3)])
            frames.append({
                "img": _encode_png_b64(obs),
                "pred": [round(pred_lin, 3), round(pred_ang, 3)],
                "expert": [round(exp_lin, 3), round(exp_ang, 3)],
                "dist": round(env.distance_to_goal(), 3),
                "pts": pts,
                "trail": list(trail),
            })

        obs, done = env.step(pred_lin, pred_ang)
        if done:
            if record:
                trail.append([round(env.rx, 3), round(env.ry, 3)])
                frames.append({
                    "img": _encode_png_b64(obs),
                    "pred": [round(pred_lin, 3), round(pred_ang, 3)],
                    "expert": [0.0, 0.0],
                    "dist": round(env.distance_to_goal(), 3),
                    "pts": frames[-1]["pts"] if frames else [],
                    "trail": list(trail),
                })
            return True, env.distance_to_goal(), frames

    return False, env.distance_to_goal(), frames


def eval_vla(
    model: nn.Module,
    vocab: dict[str, int],
    device: torch.device | str,
    num_episodes: int = 30,
    max_steps: int = 80,
    seed: int = 9999,
    top_k_points: int = 12,
    save_html: str = "eval_vla_live.html",
):
    """Run 30 unseen episodes (10 per object) + 3-command same-map showcase."""
    model.eval()
    env = Nav2DVLAEnv(img_size=128)

    captured: dict[str, torch.Tensor] = {}
    pool_layer = getattr(model, "pool", None)
    handle = None
    if pool_layer is not None:
        def _hook(_mod, _inp, out):
            captured["ssm"] = out.detach().cpu()
        handle = pool_layer.register_forward_hook(_hook)

    recorded: list[dict] = []
    per_obj_ok = {0: 0, 1: 0, 2: 0}
    per_obj_tot = {0: 0, 1: 0, 2: 0}
    final_dists: list[float] = []

    try:
        with torch.no_grad():
            # 1) Special Showcase: SAME starting map, 3 DIFFERENT commands!
            demo_cmds = [
                (0, "kirmizi daireye git"),
                (1, "yesil kareye git"),
                (2, "mor elmasa git"),
            ]
            for tid, cmd in demo_cmds:
                demo_rng = np.random.default_rng(777)
                obs, _, _ = env.reset(demo_rng, target_id=tid, command=cmd)
                ok, dist, frames = _run_single_episode(
                    model, env, vocab, device, obs, cmd, max_steps, True, top_k_points, captured
                )
                recorded.append({
                    "label": f"[AYNI HARİTA] \"{cmd}\" ({'Başarılı' if ok else 'Başarısız'}, {len(frames)} adım)",
                    "command": cmd,
                    "success": ok,
                    "frames": frames,
                })

            # 2) Standard 30 unseen episodes (10 per object)
            rng = np.random.default_rng(seed)
            for ep in range(num_episodes):
                tid = ep % 3
                obs, cmd, _ = env.reset(rng, target_id=tid)
                record = ep < 12
                ok, dist, frames = _run_single_episode(
                    model, env, vocab, device, obs, cmd, max_steps, record, top_k_points, captured
                )
                per_obj_tot[tid] += 1
                if ok:
                    per_obj_ok[tid] += 1
                final_dists.append(dist)
                if record:
                    recorded.append({
                        "label": f"Ep {ep+1}: \"{cmd}\" ({'Başarılı' if ok else 'Başarısız'}, {len(frames)} adım)",
                        "command": cmd,
                        "success": ok,
                        "frames": frames,
                    })
    finally:
        if handle is not None:
            handle.remove()

    total_ok = sum(per_obj_ok.values())
    mean_dist = float(np.mean(final_dists))
    print(f"Mini-VLA Eval ({num_episodes} yeni episode): {total_ok}/{num_episodes} (%{100*total_ok/num_episodes:.1f}) | ort. son mesafe: {mean_dist:.3f}")
    for obj in OBJECTS:
        i = obj["id"]
        print(f"  - {obj['name']:14s}: {per_obj_ok[i]}/{per_obj_tot[i]}")

    html_str = _build_html(recorded, total_ok, num_episodes, mean_dist)
    if save_html:
        out_path = os.path.abspath(save_html)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html_str)
        print(f"Canli Mini-VLA izleyici kaydedildi: {out_path}")

    try:
        from IPython.display import HTML, display
        display(HTML(html_str))
    except ImportError:
        pass

    return {"successes": total_ok, "total": num_episodes, "per_object": per_obj_ok, "mean_final_dist": mean_dist}


def _build_html(episodes: list[dict], successes: int, total: int, mean_dist: float) -> str:
    payload = json.dumps(episodes)
    uid = f"vlaviz_{abs(hash(payload)) % 100000}"
    return f"""
<div id="{uid}" style="font-family:system-ui,-apple-system,sans-serif;max-width:760px;background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:10px;padding:14px;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;border-bottom:1px solid #334155;padding-bottom:8px;">
    <div>
      <strong style="font-size:14px;">Mini-VLA Canlı İzleyici (Doğal Dil + Spatial Softmax)</strong>
      <span style="margin-left:10px;font-size:12px;color:#94a3b8;">Başarı: <b style="color:#4ade80;">{successes}/{total}</b> | Ort. mesafe: <b>{mean_dist:.3f}</b></span>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <select class="ep-sel" style="background:#1e293b;color:#e2e8f0;border:1px solid #475569;border-radius:6px;padding:4px 8px;font-size:12px;max-width:340px;"></select>
      <label style="font-size:12px;color:#cbd5e1;display:flex;align-items:center;gap:4px;cursor:pointer;">
        <input type="checkbox" class="chk-pts" checked /> Spatial Softmax +
      </label>
    </div>
  </div>

  <div style="display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;">
    <canvas class="map-cv" width="320" height="320" style="border-radius:8px;border:1px solid #475569;display:block;image-rendering:pixelated;"></canvas>

    <div style="flex:1;min-width:250px;display:flex;flex-direction:column;gap:10px;font-size:12px;">
      <div style="background:#2e1065;border:1px solid #7c3aed;border-radius:8px;padding:10px;">
        <div style="color:#c4b5fd;font-size:11px;font-weight:600;">VERİLEN DOĞAL DİL KOMUTU</div>
        <div class="cmd-line" style="font-size:15px;font-weight:700;color:#ffffff;margin-top:3px;"></div>
      </div>

      <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;padding:10px;">
        <div style="color:#94a3b8;margin-bottom:5px;font-weight:600;">Durum</div>
        <div class="stat-line" style="font-family:monospace;font-size:13px;"></div>
      </div>

      <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;padding:10px;">
        <div style="color:#94a3b8;margin-bottom:6px;font-weight:600;">Action: Model (Mavi) vs Uzman (Yeşil)</div>
        <div style="margin-bottom:8px;">
          <div style="display:flex;justify-content:space-between;font-family:monospace;">
            <span>linear_x</span><span class="val-lin"></span>
          </div>
          <div style="height:8px;background:#0f172a;border-radius:4px;margin-top:3px;position:relative;overflow:hidden;">
            <div class="bar-lin-exp" style="position:absolute;top:0;bottom:0;background:#22c55e;opacity:0.45;"></div>
            <div class="bar-lin-pred" style="position:absolute;top:2px;bottom:2px;background:#38bdf8;border-radius:2px;"></div>
          </div>
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;font-family:monospace;">
            <span>angular_z</span><span class="val-ang"></span>
          </div>
          <div style="height:8px;background:#0f172a;border-radius:4px;margin-top:3px;position:relative;overflow:hidden;">
            <div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:#64748b;"></div>
            <div class="bar-ang-exp" style="position:absolute;top:0;bottom:0;background:#22c55e;opacity:0.45;"></div>
            <div class="bar-ang-pred" style="position:absolute;top:2px;bottom:2px;background:#38bdf8;border-radius:2px;"></div>
          </div>
        </div>
      </div>

      <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;padding:9px;color:#94a3b8;line-height:1.45;">
        <div>🔴 Kırmızı daire · 🟩 Yeşil kare · 🟣 Mor elmas</div>
        <div><span style="color:#38bdf8;">▲</span> Mavi üçgen: Robot · <span style="color:#4ade80;">+</span> Top-12 Spatial Softmax</div>
      </div>
    </div>
  </div>

  <div style="display:flex;align-items:center;gap:8px;margin-top:12px;padding-top:10px;border-top:1px solid #334155;">
    <button class="btn-play" style="background:#7c3aed;color:white;border:none;border-radius:6px;padding:5px 12px;font-size:12px;cursor:pointer;font-weight:600;">Oynat</button>
    <button class="btn-prev" style="background:#1e293b;color:#e2e8f0;border:1px solid #475569;border-radius:6px;padding:5px 9px;font-size:12px;cursor:pointer;">←</button>
    <button class="btn-next" style="background:#1e293b;color:#e2e8f0;border:1px solid #475569;border-radius:6px;padding:5px 9px;font-size:12px;cursor:pointer;">→</button>
    <input type="range" class="step-slider" min="0" max="0" value="0" style="flex:1;accent-color:#a78bfa;cursor:pointer;" />
    <span class="step-label" style="font-family:monospace;font-size:12px;min-width:60px;text-align:right;">0 / 0</span>
  </div>
</div>

<script>
(function() {{
  const root = document.getElementById("{uid}");
  const data = {payload};
  const sel = root.querySelector(".ep-sel");
  const chkPts = root.querySelector(".chk-pts");
  const cv = root.querySelector(".map-cv");
  const ctx = cv.getContext("2d");
  const cmdLine = root.querySelector(".cmd-line");
  const statLine = root.querySelector(".stat-line");
  const valLin = root.querySelector(".val-lin");
  const valAng = root.querySelector(".val-ang");
  const barLinPred = root.querySelector(".bar-lin-pred");
  const barLinExp = root.querySelector(".bar-lin-exp");
  const barAngPred = root.querySelector(".bar-ang-pred");
  const barAngExp = root.querySelector(".bar-ang-exp");
  const btnPlay = root.querySelector(".btn-play");
  const btnPrev = root.querySelector(".btn-prev");
  const btnNext = root.querySelector(".btn-next");
  const slider = root.querySelector(".step-slider");
  const stepLabel = root.querySelector(".step-label");

  let epIdx = 0, frameIdx = 0, timer = null;

  data.forEach((ep, i) => {{
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = ep.label;
    sel.appendChild(opt);
  }});

  function setBarSigned(el, v) {{
    const cl = Math.max(-1, Math.min(1, v));
    el.style.left = (cl >= 0 ? 50 : 50 + cl * 50) + "%";
    el.style.width = (Math.abs(cl) * 50) + "%";
  }}
  function setBarPos(el, v) {{
    el.style.left = "0%";
    el.style.width = (Math.max(0, Math.min(1, v)) * 100) + "%";
  }}

  function draw() {{
    const ep = data[epIdx];
    const fr = ep.frames[frameIdx];
    slider.max = Math.max(0, ep.frames.length - 1);
    slider.value = frameIdx;
    stepLabel.textContent = `${{frameIdx + 1}} / ${{ep.frames.length}}`;
    cmdLine.textContent = `“${{ep.command}}”`;
    statLine.textContent = `Adım ${{frameIdx + 1}} | Mesafe: ${{fr.dist.toFixed(3)}} | ${{ep.success ? "BAŞARILI" : "ULAŞAMADI"}}`;

    valLin.textContent = `M:${{fr.pred[0].toFixed(2)}} / U:${{fr.expert[0].toFixed(2)}}`;
    valAng.textContent = `M:${{fr.pred[1].toFixed(2)}} / U:${{fr.expert[1].toFixed(2)}}`;
    setBarPos(barLinPred, fr.pred[0]); setBarPos(barLinExp, fr.expert[0]);
    setBarSigned(barAngPred, fr.pred[1]); setBarSigned(barAngExp, fr.expert[1]);

    const im = new Image();
    im.onload = () => {{
      ctx.clearRect(0, 0, 320, 320);
      ctx.drawImage(im, 0, 0, 320, 320);
      if (fr.trail.length > 1) {{
        ctx.save();
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        fr.trail.forEach((pt, idx) => {{
          const px = (pt[0] + 1) * 0.5 * 320, py = (pt[1] + 1) * 0.5 * 320;
          if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }});
        ctx.stroke();
        ctx.restore();
      }}
      if (chkPts.checked && fr.pts) {{
        ctx.save();
        ctx.strokeStyle = "#16a34a";
        ctx.lineWidth = 2;
        fr.pts.forEach(p => {{
          const px = (p[0] + 1) * 0.5 * 320, py = (p[1] + 1) * 0.5 * 320;
          ctx.beginPath(); ctx.moveTo(px - 5, py); ctx.lineTo(px + 5, py); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(px, py - 5); ctx.lineTo(px, py + 5); ctx.stroke();
        }});
        ctx.restore();
      }}
    }};
    im.src = "data:image/png;base64," + fr.img;
  }}

  function stop() {{ if (timer) {{ clearInterval(timer); timer = null; btnPlay.textContent = "Oynat"; }} }}
  btnPlay.addEventListener("click", () => {{
    if (timer) {{ stop(); return; }}
    btnPlay.textContent = "Durdur";
    timer = setInterval(() => {{
      if (frameIdx < data[epIdx].frames.length - 1) {{ frameIdx++; draw(); }} else {{ stop(); }}
    }}, 110);
  }});
  btnPrev.addEventListener("click", () => {{ stop(); if (frameIdx > 0) {{ frameIdx--; draw(); }} }});
  btnNext.addEventListener("click", () => {{ stop(); if (frameIdx < data[epIdx].frames.length - 1) {{ frameIdx++; draw(); }} }});
  slider.addEventListener("input", e => {{ stop(); frameIdx = parseInt(e.target.value, 10); draw(); }});
  sel.addEventListener("change", e => {{ stop(); epIdx = parseInt(e.target.value, 10); frameIdx = 0; draw(); }});
  chkPts.addEventListener("change", draw);
  draw();
}})();
</script>
"""
