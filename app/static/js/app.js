/* Medical Cost Estimator - frontend interactions.
 * Live BMI chip, smoker toggle, async prediction, animated cost readout + scale.
 */
(() => {
  "use strict";

  const form = document.getElementById("cost-form");
  const btn = document.getElementById("predict-btn");
  const errorEl = document.getElementById("form-error");
  const idle = document.getElementById("result-idle");
  const outcome = document.getElementById("result-outcome");

  // ---- Smoker toggle ----
  let smoker = "no";
  const seg = document.querySelector('.seg[data-field="smoker"]');
  seg.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      seg.querySelectorAll("button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      smoker = b.dataset.val;
    });
  });

  // ---- Live BMI category chip ----
  const bmiChip = document.getElementById("bmi-chip");
  document.getElementById("bmi").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    if (!v) { bmiChip.hidden = true; return; }
    let label, tone;
    if (v < 18.5) [label, tone] = ["Underweight", "warn"];
    else if (v < 25) [label, tone] = ["Normal", "ok"];
    else if (v < 30) [label, tone] = ["Overweight", "warn"];
    else [label, tone] = ["Obese", "high"];
    bmiChip.textContent = label;
    bmiChip.dataset.tone = tone;
    bmiChip.hidden = false;
  });

  // ---- Animated cost readout ----
  const readout = document.getElementById("cost-readout");
  const marker = document.getElementById("scale-marker");

  const money = (n) => "$" + Math.round(n).toLocaleString("en-US");

  const animateCost = (cost, position) => {
    marker.style.left = `${position}%`;
    const duration = 900;
    const start = performance.now();
    const tick = (now) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      readout.textContent = money(cost * eased);
      if (t < 1) requestAnimationFrame(tick);
      else readout.textContent = money(cost);
    };
    requestAnimationFrame(tick);
  };

  const renderOutcome = (data) => {
    const verdict = document.getElementById("verdict");
    verdict.dataset.band = data.band;
    verdict.textContent =
      data.band === "higher" ? "Higher than average"
      : data.band === "moderate" ? "Around average" : "Lower than average";
    document.getElementById("note").textContent = data.note;

    idle.hidden = true;
    outcome.hidden = false;
    requestAnimationFrame(() => animateCost(data.predicted_cost, data.position));
  };

  const collect = () => ({
    age: document.getElementById("age").value,
    sex: document.getElementById("sex").value,
    bmi: document.getElementById("bmi").value,
    children: document.getElementById("children").value,
    smoker,
    region: document.getElementById("region").value,
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errorEl.hidden = true;
    const payload = collect();
    if (!payload.age || !payload.bmi || payload.children === "") {
      errorEl.textContent = "Please fill in age, BMI, and children.";
      errorEl.hidden = false;
      return;
    }

    btn.disabled = true;
    btn.textContent = "Estimating\u2026";
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Something went wrong.");
      renderOutcome(data);
    } catch (err) {
      errorEl.textContent = err.message;
      errorEl.hidden = false;
    } finally {
      btn.disabled = false;
      btn.textContent = "Estimate cost";
    }
  });

  form.addEventListener("reset", () => {
    outcome.hidden = true;
    idle.hidden = false;
    errorEl.hidden = true;
    bmiChip.hidden = true;
    seg.querySelectorAll("button").forEach((b, i) => b.classList.toggle("active", i === 0));
    smoker = "no";
  });
})();
