function plotLayout(extra = {}) {
  const base = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, sans-serif', color: '#a1a1aa', size: 11.5 },
    margin: { t: 12, r: 16, b: 36, l: 48 },
    xaxis: { gridcolor: '#27272a', zerolinecolor: '#27272a' },
    yaxis: { gridcolor: '#27272a', zerolinecolor: '#27272a' },
    legend: { orientation: 'h', y: 1.12, x: 0, font: { size: 11 } },
  };
  return {
    ...base,
    ...extra,
    xaxis: { ...base.xaxis, ...(extra.xaxis || {}) },
    yaxis: { ...base.yaxis, ...(extra.yaxis || {}) },
    margin: { ...base.margin, ...(extra.margin || {}) },
  };
}

function formatMarkdown(text) {
  return String(text || '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/\*\*(.+?)\*\*/g, '<strong style="color:#fafafa;">$1</strong>')
    .replace(/\[Review\s+(\d+)\]/g, '<span style="color:#ff6b85;font-weight:600;">[Review $1]</span>')
    .replace(/^\s*[\*\-]\s+/gm, '• ');
}

const TAB_META = {
  overview: ['Market Overview', '4 US Markets (Austin, Chicago, Seattle, Boston) · 100% USD'],
  simulator: ['Fair-Value Price Simulator', 'Real-time LightGBM prediction with exact TreeSHAP explanations'],
  sql: ['AI SQL Analyst', 'Two-layer read-only Text-to-SQL powered by Gemini & PostgreSQL'],
  reviews: ['Guest Review RAG', 'Semantic search over 40,000 recent reviews with inline citations'],
};

const SQL_EXAMPLES = [
  'Which city has the highest median nightly price?',
  'Compare median price between Superhosts and non-Superhosts for Entire home/apt in Chicago',
  'Top 5 neighbourhoods in Austin by active listings and median price',
  'Which 5 neighbourhoods in Seattle have the highest share of Underpriced listings (min 30 listings)?',
];

const RAG_EXAMPLES = [
  'What noise or cleanliness issues do guests mention in Seattle?',
  'What complaints appear in Overpriced listings in Austin?',
  'Why do guests love walkable downtown stays in Boston?',
  'What gives great value for money in Underpriced Chicago listings?',
];

let simOptions = null;

// Navigation
document.querySelectorAll('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    const tab = btn.dataset.tab;
    document.getElementById(`tab-${tab}`).classList.add('active');
    document.getElementById('page-title').textContent = TAB_META[tab][0];
    document.getElementById('page-sub').textContent = TAB_META[tab][1];
    window.dispatchEvent(new Event('resize'));
  });
});

function renderTable(columns, rows) {
  if (!rows.length) return '<p class="muted">No rows returned.</p>';
  const head = columns.map(c => `<th>${c}</th>`).join('');
  const body = rows.map(r => `<tr>${columns.map(c => `<td>${r[c] ?? '—'}</td>`).join('')}</tr>`).join('');
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

async function initHealth() {
  try {
    const r = await fetch('/api/health');
    const d = await r.json();
    document.getElementById('health-pill').innerHTML =
      `<span class="status-dot"></span> Online · ${d.active_listings.toLocaleString()} listings`;
  } catch {
    document.getElementById('health-pill').textContent = 'Offline';
  }
}

async function initOverview() {
  const r = await fetch('/api/overview');
  const d = await r.json();

  document.getElementById('kpi-listings').textContent = d.kpis.priced_listings.toLocaleString();
  document.getElementById('kpi-reviews').textContent = (d.kpis.total_reviews / 1e6).toFixed(2) + 'M';
  document.getElementById('kpi-mae').textContent = `$${d.kpis.ml_mae_usd}`;
  document.getElementById('kpi-mae-imp').textContent = `-${d.kpis.ml_mae_improvement_pct}% vs baseline · Log R² ${d.kpis.ml_r2_log}`;
  document.getElementById('kpi-eval').textContent = d.kpis.ai_eval_score;

  const cities = d.city_summary.map(x => x.city_name);
  Plotly.newPlot('chart-city-price', [
    { name: 'Median Price', x: cities, y: d.city_summary.map(x => x.median_price_usd), type: 'bar', marker: { color: '#ff385c' } },
    { name: 'Avg Price', x: cities, y: d.city_summary.map(x => x.avg_price_usd), type: 'bar', marker: { color: '#3f3f46' } },
  ], plotLayout({ barmode: 'group', yaxis: { tickprefix: '$' } }), { displayModeBar: false, responsive: true });

  const tierColors = { 'Underpriced': '#10b981', 'Fairly Priced': '#38bdf8', 'Overpriced': '#ff385c' };
  const tierTraces = ['Underpriced', 'Fairly Priced', 'Overpriced'].map(tier => ({
    name: tier,
    x: cities,
    y: cities.map(c => {
      const m = d.pricing_tiers.find(t => t.city_name === c && t.pricing_tier === tier);
      return m ? m.listing_count : 0;
    }),
    type: 'bar',
    marker: { color: tierColors[tier] },
  }));
  Plotly.newPlot('chart-tiers', tierTraces, plotLayout({ barmode: 'stack' }), { displayModeBar: false, responsive: true });

  const shapRev = [...d.shap_importance].reverse();
  Plotly.newPlot('chart-shap-global', [{
    x: shapRev.map(x => x.mean_abs_shap_log),
    y: shapRev.map(x => x.feature),
    type: 'bar',
    orientation: 'h',
    marker: { color: '#38bdf8' },
  }], plotLayout({ margin: { t: 8, r: 16, b: 32, l: 165 }, yaxis: { type: 'category' } }), { displayModeBar: false, responsive: true });

  const cols = ['city_name', 'priced_listings', 'median_price_usd', 'superhost_pct', 'avg_rating'];
  document.getElementById('city-table-wrap').innerHTML = renderTable(cols, d.city_summary);
}

async function initSimulator() {
  const r = await fetch('/api/meta/options');
  simOptions = await r.json();

  const citySel = document.getElementById('sim-city');
  const nbSel = document.getElementById('sim-nb');
  const roomSel = document.getElementById('sim-room');
  const propSel = document.getElementById('sim-prop');

  citySel.innerHTML = simOptions.cities.map(c => `<option value="${c}">${c}</option>`).join('');
  roomSel.innerHTML = simOptions.room_types.map(x => `<option value="${x}">${x}</option>`).join('');
  propSel.innerHTML = simOptions.property_types.map(x => `<option value="${x}">${x}</option>`).join('');

  function populateNb() {
    const nbs = simOptions.city_neighbourhoods[citySel.value] || [];
    nbSel.innerHTML = nbs.map(n => `<option value="${n}">${n}</option>`).join('');
  }
  citySel.addEventListener('change', populateNb);
  populateNb();

  const defaults = new Set(['has_ac', 'has_kitchen', 'has_parking', 'has_washer_dryer']);
  const pillsBox = document.getElementById('sim-amenities');
  pillsBox.innerHTML = simOptions.amenities.map(a => {
    const label = a.replace('has_', '').replaceAll('_', ' ');
    return `<span class="pill ${defaults.has(a) ? 'selected' : ''}" data-val="${a}">${label}</span>`;
  }).join('');
  pillsBox.querySelectorAll('.pill').forEach(p => p.addEventListener('click', () => p.classList.toggle('selected')));

  document.getElementById('sim-form').addEventListener('submit', async e => {
    e.preventDefault();
    const btn = document.getElementById('sim-btn');
    btn.disabled = true;
    btn.textContent = 'Predicting...';
    const selectedAmenities = [...pillsBox.querySelectorAll('.pill.selected')].map(p => p.dataset.val);
    const askRaw = document.getElementById('sim-ask').value;

    const payload = {
      city_name: citySel.value,
      neighbourhood_cleansed: nbSel.value,
      room_type: roomSel.value,
      property_type_grouped: propSel.value,
      accommodates: Number(document.getElementById('sim-accom').value),
      bedrooms: Number(document.getElementById('sim-bedr').value),
      bathrooms: Number(document.getElementById('sim-bath').value),
      beds: Number(document.getElementById('sim-beds').value),
      minimum_nights: Number(document.getElementById('sim-minn').value),
      host_is_superhost: document.getElementById('sim-superhost').checked,
      instant_bookable: document.getElementById('sim-instant').checked,
      amenities: selectedAmenities,
      asking_price_usd: askRaw ? Number(askRaw) : null,
    };

    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const res = await resp.json();
      document.getElementById('pred-price').textContent = `$${res.predicted_price_usd.toFixed(2)}`;
      document.getElementById('pred-dist').textContent = `${payload.neighbourhood_cleansed}, ${payload.city_name} · ${res.distance_to_center_km} km from downtown`;

      const tierBox = document.getElementById('pred-tier-box');
      if (res.pricing_tier) {
        const cls = res.pricing_tier === 'Overpriced' ? 'tier-over' : (res.pricing_tier === 'Underpriced' ? 'tier-under' : 'tier-fair');
        const sign = res.price_gap_pct >= 0 ? '+' : '';
        tierBox.innerHTML = `<span class="tier-badge ${cls}">${res.pricing_tier} (${sign}${res.price_gap_pct}%)</span>`;
      } else {
        tierBox.innerHTML = '';
      }

      const dr = [...res.shap_drivers].reverse();
      Plotly.newPlot('chart-shap-local', [{
        x: dr.map(x => x.impact_pct),
        y: dr.map(x => x.feature),
        type: 'bar',
        orientation: 'h',
        marker: { color: dr.map(x => x.impact_pct >= 0 ? '#ff385c' : '#10b981') },
      }], plotLayout({
        margin: { t: 8, r: 16, b: 36, l: 165 },
        xaxis: { ticksuffix: '%', title: 'TreeSHAP Impact on Nightly Price' },
        yaxis: { type: 'category' },
      }), { displayModeBar: false, responsive: true });
    } finally {
      btn.disabled = false;
      btn.textContent = 'Predict Fair Nightly Price';
    }
  });
}

function initCopilots() {
  // SQL chips
  const sqlChips = document.getElementById('sql-chips');
  sqlChips.innerHTML = SQL_EXAMPLES.map(q => `<button type="button" class="chip">${q}</button>`).join('');
  sqlChips.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => {
    document.getElementById('sql-input').value = c.textContent;
    document.getElementById('sql-form').requestSubmit();
  }));

  document.getElementById('sql-form').addEventListener('submit', async e => {
    e.preventDefault();
    const q = document.getElementById('sql-input').value.trim();
    const btn = document.getElementById('sql-btn');
    const out = document.getElementById('sql-output');
    btn.disabled = true; btn.textContent = 'Running...';
    out.innerHTML = '<div class="card muted">Generating validated read-only SQL & querying PostgreSQL...</div>';
    try {
      const r = await fetch('/api/ai/sql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || `Request failed (${r.status})`);
      out.innerHTML = `
        <div class="card">
          <div class="card-title">Grounded Answer (${d.row_count} rows · Attempt ${d.attempts})</div>
          <div class="answer-box">${formatMarkdown(d.answer)}</div>
          <details style="margin-top:12px;">
            <summary class="muted" style="cursor:pointer;">Inspect Verified Read-Only SQL</summary>
            <pre class="sql-code">${d.sql}</pre>
          </details>
        </div>
        <div class="card">
          <div class="card-title">Query Result Table</div>
          <div class="table-wrap">${renderTable(d.columns, d.rows)}</div>
        </div>`;
    } catch (err) {
      out.innerHTML = `<div class="card muted">Error: ${err.message}</div>`;
    } finally {
      btn.disabled = false; btn.textContent = 'Run Analyst';
    }
  });

  // RAG chips
  const ragChips = document.getElementById('rag-chips');
  ragChips.innerHTML = RAG_EXAMPLES.map(q => `<button type="button" class="chip">${q}</button>`).join('');
  ragChips.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => {
    document.getElementById('rag-input').value = c.textContent;
    document.getElementById('rag-form').requestSubmit();
  }));

  document.getElementById('rag-form').addEventListener('submit', async e => {
    e.preventDefault();
    const q = document.getElementById('rag-input').value.trim();
    const btn = document.getElementById('rag-btn');
    const out = document.getElementById('rag-output');
    btn.disabled = true; btn.textContent = 'Searching...';
    out.innerHTML = '<div class="card muted">Retrieving top reviews from FAISS & synthesizing cited answer...</div>';
    try {
      const r = await fetch('/api/ai/reviews', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: q,
          city: document.getElementById('rag-city').value,
          pricing_tier: document.getElementById('rag-tier').value,
          top_k: 6,
        }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || `Request failed (${r.status})`);
      const cards = d.reviews.map((rev, idx) => `
        <div class="review-card">
          <div class="review-meta">
            <strong>[Review ${idx + 1}] ${rev.city_name} · ${rev.neighbourhood_cleansed}</strong>
            <span>$${Math.round(rev.price_usd)} (${rev.pricing_tier}) · sim ${Number(rev.similarity).toFixed(3)}</span>
          </div>
          <div class="review-text">${rev.comments_clean}</div>
        </div>`).join('');
      out.innerHTML = `
        <div class="card">
          <div class="card-title">Cited Guest Insights</div>
          <div class="answer-box">${formatMarkdown(d.answer)}</div>
        </div>
        <div class="review-grid">${cards}</div>`;
    } catch (err) {
      out.innerHTML = `<div class="card muted">Error: ${err.message}</div>`;
    } finally {
      btn.disabled = false; btn.textContent = 'Search Reviews';
    }
  });
}

initCopilots();
Promise.allSettled([initHealth(), initOverview(), initSimulator()]);