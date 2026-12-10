"""Evaluate a trained 2D navigation policy and render an interactive live viewer
showing the robot trajectory, predicted vs expert actions, and top Spatial Softmax keypoints.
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

from sim_2d import Nav2DEnv


def _find_first_linear(module: nn.Module) -> nn.Linear | None:
    if isinstance(module, nn.Linear):
        return module
    for m in module.modules():
        if isinstance(m, nn.Linear):
            return m
    return None


def _top_channel_indices(model: nn.Module, num_channels: int, top_k: int = 12) -> list[int]:
    """Pick the top_k channels with largest weight magnitude in the head Linear layer."""
    fc = getattr(model, "fc", None)
    linear = _find_first_linear(fc) if fc is not None else None
    if linear is None or linear.weight.shape[1] != num_channels * 2:
        return list(range(min(top_k, num_channels)))

    w = linear.weight.detach().abs().mean(dim=0)  # (2*C,)
    importance = w[:num_channels] + w[num_channels:]  # (C,)
    top_idx = torch.topk(importance, k=min(top_k, num_channels)).indices.cpu().tolist()
    return top_idx


def _encode_png_b64(chw_uint8: np.ndarray) -> str:
    hwc = np.transpose(chw_uint8, (1, 2, 0))
    buf = io.BytesIO()
    Image.fromarray(hwc).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def eval_and_visualize(
    model: nn.Module,
    device: torch.device | str,
    num_episodes: int = 20,
    viz_episodes: int = 20,
    max_steps: int = 120,
    seed: int = 9999,
    top_k_points: int = 12,
    save_html: str = "eval_live.html",
):
    """Run closed-loop rollout on unseen episodes and display a live interactive HTML player."""
    model.eval()
    env = Nav2DEnv(img_size=128)
    rng = np.random.default_rng(seed)

    # Hook SpatialSoftmax output (B, 2*C)
    captured: dict[str, torch.Tensor] = {}
    pool_layer = getattr(model, "pool", None)
    handle = None
    if pool_layer is not None:
        def _hook(_mod, _inp, out):
            captured["ssm"] = out.detach().cpu()
        handle = pool_layer.register_forward_hook(_hook)

    successes = 0
    final_dists: list[float] = []
    recorded_episodes: list[dict] = []

    try:
        with torch.no_grad():
            for ep in range(num_episodes):
                obs = env.reset(rng)
                record = ep < viz_episodes
                frames = []
                trail: list[list[float]] = []

                for step_idx in range(max_steps):
                    exp_lin, exp_ang = env.expert_action()
                    x = torch.from_numpy(obs.copy()).float().unsqueeze(0).to(device) / 255.0
                    pred = model(x)[0].cpu().numpy()
                    pred_lin, pred_ang = float(pred[0]), float(pred[1])

                    if record:
                        pts = []
                        if "ssm" in captured and captured["ssm"].ndim == 2:
                            vec = captured["ssm"][0]
                            c_dim = vec.shape[0] // 2
                            top_ids = _top_channel_indices(model, c_dim, top_k=top_k_points)
                            for ch in top_ids:
                                pts.append([
                                    round(float(vec[ch]), 3),
                                    round(float(vec[c_dim + ch]), 3),
                                    int(ch),
                                ])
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
                        successes += 1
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
                        break

                final_dists.append(env.distance_to_goal())
                if record:
                    recorded_episodes.append({
                        "ep": ep + 1,
                        "success": env.distance_to_goal() < env.goal_radius,
                        "steps": len(frames),
                        "frames": frames,
                    })
    finally:
        if handle is not None:
            handle.remove()

    rate = 100.0 * successes / num_episodes
    mean_dist = float(np.mean(final_dists))
    print(f"Eval sonucu ({num_episodes} yeni episode): {successes}/{num_episodes} basarili (%{rate:.1f}) | ort. son mesafe: {mean_dist:.3f}")

    html_str = _build_html(recorded_episodes, successes, num_episodes, mean_dist)
    if save_html:
        out_path = os.path.abspath(save_html)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html_str)
        print(f"Canli goruntuleyici kaydedildi: {out_path}")

    try:
        from IPython.display import HTML, display
        display(HTML(html_str))
    except ImportError:
        pass

    return {"successes": successes, "total": num_episodes, "mean_final_dist": mean_dist}


def _build_html(episodes: list[dict], successes: int, total: int, mean_dist: float) -> str:
    payload = json.dumps(episodes)
    uid = f"navviz_{abs(hash(payload)) % 100000}"
    return f"""
<div id="{uid}" style="font-family:system-ui,-apple-system,sans-serif;max-width:740px;background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:10px;padding:14px;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;border-bottom:1px solid #334155;padding-bottom:8px;">
    <div>
      <strong style="font-size:14px;">Canlı Rollout &amp; Spatial Softmax İzleyici</strong>
      <span style="margin-left:10px;font-size:12px;color:#94a3b8;">Başarı: <b style="color:#4ade80;">{successes}/{total}</b> | Ort. son mesafe: <b>{mean_dist:.3f}</b></span>
    </div>
    <div style="display:flex;gap:6px;align-items:center;">
      <select class="ep-sel" style="background:#1e293b;color:#e2e8f0;border:1px solid #475569;border-radius:6px;padding:3px 8px;font-size:12px;"></select>
      <label style="font-size:12px;color:#cbd5e1;display:flex;align-items:center;gap:4px;cursor:pointer;">
        <input type="checkbox" class="chk-pts" checked /> Spatial Softmax noktaları
      </label>
    </div>
  </div>

  <div style="display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;">
    <div style="position:relative;">
      <canvas class="map-cv" width="320" height="320" style="border-radius:8px;border:1px solid #475569;display:block;image-rendering:pixelated;"></canvas>
    </div>

    <div style="flex:1;min-width:240px;display:flex;flex-direction:column;gap:10px;font-size:12px;">
      <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;padding:10px;">
        <div style="color:#94a3b8;margin-bottom:6px;font-weight:600;">Durum</div>
        <div class="stat-line" style="font-family:monospace;font-size:13px;"></div>
      </div>

      <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;padding:10px;">
        <div style="color:#94a3b8;margin-bottom:6px;font-weight:600;">Action: Model (Mavi) vs Uzman (Yeşil)</div>
        <div style="margin-bottom:8px;">
          <div style="display:flex;justify-content:space-between;font-family:monospace;">
            <span>linear_x (ileri)</span><span class="val-lin"></span>
          </div>
          <div style="height:8px;background:#0f172a;border-radius:4px;margin-top:3px;position:relative;overflow:hidden;">
            <div class="bar-lin-exp" style="position:absolute;top:0;bottom:0;background:#22c55e;opacity:0.45;"></div>
            <div class="bar-lin-pred" style="position:absolute;top:2px;bottom:2px;background:#38bdf8;border-radius:2px;"></div>
          </div>
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;font-family:monospace;">
            <span>angular_z (dönüş)</span><span class="val-ang"></span>
          </div>
          <div style="height:8px;background:#0f172a;border-radius:4px;margin-top:3px;position:relative;overflow:hidden;">
            <div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:#64748b;"></div>
            <div class="bar-ang-exp" style="position:absolute;top:0;bottom:0;background:#22c55e;opacity:0.45;"></div>
            <div class="bar-ang-pred" style="position:absolute;top:2px;bottom:2px;background:#38bdf8;border-radius:2px;"></div>
          </div>
        </div>
      </div>

      <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;padding:10px;color:#94a3b8;line-height:1.5;">
        <div><span style="color:#38bdf8;">●</span> Mavi üçgen: Robot (sarı burun = yön)</div>
        <div><span style="color:#ef4444;">●</span> Kırmızı daire: Hedef</div>
        <div><span style="color:#4ade80;">+</span> Yeşil artılar: En aktif 12 Spatial Softmax kanalı</div>
        <div><span style="color:#f59e0b;">---</span> Turuncu çizgi: Robotun izlediği yol</div>
      </div>
    </div>
  </div>

  <div style="display:flex;align-items:center;gap:8px;margin-top:12px;padding-top:10px;border-top:1px solid #334155;">
    <button class="btn-play" style="background:#2563eb;color:white;border:none;border-radius:6px;padding:5px 12px;font-size:12px;cursor:pointer;font-weight:600;">Oynat</button>
    <button class="btn-prev" style="background:#1e293b;color:#e2e8f0;border:1px solid #475569;border-radius:6px;padding:5px 9px;font-size:12px;cursor:pointer;">←</button>
    <button class="btn-next" style="background:#1e293b;color:#e2e8f0;border:1px solid #475569;border-radius:6px;padding:5px 9px;font-size:12px;cursor:pointer;">→</button>
    <input type="range" class="step-slider" min="0" max="0" value="0" style="flex:1;accent-color:#38bdf8;cursor:pointer;" />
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

  let epIdx = 0;
  let frameIdx = 0;
  let timer = null;

  data.forEach((ep, i) => {{
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = `Episode ${{ep.ep}} (${{ep.success ? "Başarılı" : "Başarısız"}}, ${{ep.steps}} adım)`;
    sel.appendChild(opt);
  }});

  function setBarSigned(el, v) {{
    const cl = Math.max(-1, Math.min(1, v));
    if (cl >= 0) {{
      el.style.left = "50%";
      el.style.width = (cl * 50) + "%";
    }} else {{
      el.style.left = (50 + cl * 50) + "%";
      el.style.width = (-cl * 50) + "%";
    }}
  }}

  function setBarPos(el, v) {{
    const cl = Math.max(0, Math.min(1, v));
    el.style.left = "0%";
    el.style.width = (cl * 100) + "%";
  }}

  function draw() {{
    const ep = data[epIdx];
    const fr = ep.frames[frameIdx];
    slider.max = Math.max(0, ep.frames.length - 1);
    slider.value = frameIdx;
    stepLabel.textContent = `${{frameIdx + 1}} / ${{ep.frames.length}}`;
    statLine.textContent = `Adım ${{frameIdx + 1}} | Mesafe: ${{fr.dist.toFixed(3)}} | ${{ep.success ? "HEDEFE ULAŞTI" : "ULAŞAMADI"}}`;

    valLin.textContent = `M:${{fr.pred[0].toFixed(2)}} / U:${{fr.expert[0].toFixed(2)}}`;
    valAng.textContent = `M:${{fr.pred[1].toFixed(2)}} / U:${{fr.expert[1].toFixed(2)}}`;
    setBarPos(barLinPred, fr.pred[0]);
    setBarPos(barLinExp, fr.expert[0]);
    setBarSigned(barAngPred, fr.pred[1]);
    setBarSigned(barAngExp, fr.expert[1]);

    const im = new Image();
    im.onload = () => {{
      ctx.clearRect(0, 0, 320, 320);
      ctx.drawImage(im, 0, 0, 320, 320);

      // Robot trail
      if (fr.trail.length > 1) {{
        ctx.save();
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        fr.trail.forEach((pt, idx) => {{
          const px = (pt[0] + 1) * 0.5 * 320;
          const py = (pt[1] + 1) * 0.5 * 320;
          if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }});
        ctx.stroke();
        ctx.restore();
      }}

      // Spatial Softmax keypoints
      if (chkPts.checked && fr.pts) {{
        ctx.save();
        ctx.strokeStyle = "#16a34a";
        ctx.lineWidth = 2;
        fr.pts.forEach(p => {{
          const px = (p[0] + 1) * 0.5 * 320;
          const py = (p[1] + 1) * 0.5 * 320;
          ctx.beginPath(); ctx.moveTo(px - 5, py); ctx.lineTo(px + 5, py); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(px, py - 5); ctx.lineTo(px, py + 5); ctx.stroke();
        }});
        ctx.restore();
      }}
    }};
    im.src = "data:image/png;base64," + fr.img;
  }}

  function stop() {{
    if (timer) {{ clearInterval(timer); timer = null; btnPlay.textContent = "Oynat"; }}
  }}

  btnPlay.addEventListener("click", () => {{
    if (timer) {{ stop(); return; }}
    btnPlay.textContent = "Durdur";
    timer = setInterval(() => {{
      const ep = data[epIdx];
      if (frameIdx < ep.frames.length - 1) {{
        frameIdx++;
        draw();
      }} else {{
        stop();
      }}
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
