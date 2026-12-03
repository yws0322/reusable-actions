(function () {
  // ---------- video slots: show the video once its file exists, keep the placeholder otherwise ----------
  function loadSlot(slot, src) {
    var old = slot.querySelector('video');
    if (old) old.remove();
    slot.classList.remove('has-video');
    if (!src) return;
    var v = document.createElement('video');
    v.muted = true; v.loop = true; v.autoplay = true; v.playsInline = true;
    v.setAttribute('playsinline', '');
    v.preload = 'metadata';
    if (slot.dataset.controls !== undefined) v.controls = true;
    v.addEventListener('loadeddata', function () {
      if (slot.dataset.current !== src) return;
      slot.insertBefore(v, slot.firstChild);
      slot.classList.add('has-video');
      var p = v.play(); if (p && p.catch) p.catch(function () {});
    });
    slot.dataset.current = src;
    v.src = src;
  }
  document.querySelectorAll('.video-slot[data-src]').forEach(function (s) { loadSlot(s, s.dataset.src); });

  // ---------- horizontal bars ----------
  function renderBars(el, rows, max) {
    el.innerHTML = rows.map(function (r) {
      return '<div class="bar-row' + (r.ours ? ' ours' : '') + '">' +
        '<div class="bar-name">' + r.name + '</div>' +
        '<div class="bar-track"><div class="bar-fill" style="width:0"></div></div>' +
        '<div class="bar-val">' + r.v.toFixed(1) + '</div></div>';
    }).join('');
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        el.querySelectorAll('.bar-fill').forEach(function (f, i) {
          f.style.width = (100 * rows[i].v / max) + '%';
        });
      });
    });
  }

  try {
  // ---------- grouped bars (one small chart per evaluation setting) ----------
  function renderGroups(el, groups, max) {
    var legend = '<div class="cols-legend">' + methods.map(function (m, k) {
      return '<span><i class="m' + k + '"></i>' + m + '</span>';
    }).join('') + '</div>';
    el.innerHTML = legend + '<div class="colgroups n' + groups.length + '">' + groups.map(function (g) {
      return '<div class="colgroup"><div class="cols">' + g.rows.map(function (r, k) {
        return '<div class="col m' + k + (r.ours ? ' ours' : '') + '" data-h="' + (100 * r.v / max) + '" title="' +
          r.name.replace(/<[^>]+>/g, '') + ': ' + r.v.toFixed(1) + '%"><span class="v">' + r.v.toFixed(1) + '</span></div>';
      }).join('') + '</div><div class="ctitle">' + g.title + '</div></div>';
    }).join('') + '</div>';
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        el.querySelectorAll('.col').forEach(function (c) { c.style.height = c.dataset.h + '%'; });
      });
    });
  }
  var methods = ['π<sub>0.5</sub>', 'π<sub>0.5</sub>-LoRA', 'AtomicVLA', 'Ours'];
  function rowsOf(vals) { return methods.map(function (m, k) { return { name: m, v: vals[k], ours: m === 'Ours' }; }); }
  var simBars = [
    { max: 80, groups: [
      { title: 'Goal-OOD', rows: rowsOf([55.0, 69.2, 46.0, 78.8]) },
      { title: 'Spatial-OOD', rows: rowsOf([26.6, 39.2, 37.4, 54.6]) },
      { title: 'Average', rows: rowsOf([40.8, 54.2, 41.7, 66.7]) }
    ] },
    { max: 30, groups: [
      { title: '0 demos', rows: rowsOf([16.0, 12.2, 11.6, 18.4]) },
      { title: '1 demo', rows: rowsOf([11.6, 14.4, 13.0, 19.8]) },
      { title: '5 demos', rows: rowsOf([22.8, 15.0, 12.0, 24.2]) }
    ] }
  ];

  // ---------- real-world task selector ----------
  var tasks = [
    { short: 'Paper → pot, close lid', label: 'OOD', file: 'real_paper_pot_lid.mp4',
      instr: 'Put the crumpled paper in the pot, then close the lid', ours: 88.0, base: 68.0 },
    { short: 'Black ball → yellow cup', label: 'OOD', file: 'real_ball_cup.mp4',
      instr: 'Put the black ball in the yellow cup', ours: 82.0, base: 72.0 },
    { short: 'Paper, tennis ball → basket', label: 'Chained', file: 'real_paper_tennis_basket.mp4',
      instr: 'Put the crumpled paper in the basket, then put the tennis ball in the basket', ours: 62.0, base: 50.0 },
    { short: 'Tennis ball → basket, button', label: 'Chained', file: 'real_tennis_basket_button.mp4',
      instr: 'Put the tennis ball in the basket, then press the green button', ours: 70.0, base: 52.0 }
  ];
  var rwList = document.getElementById('rw-list');
  if (rwList) {
    var rwVideo = document.getElementById('rw-video');
    tasks.forEach(function (t, i) {
      var b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('role', 'tab');
      b.innerHTML =
        '<span class="k">' + t.label + '</span>' +
        '<span class="t">' + t.instr + '</span>' +
        '<span class="s"><b>' + t.ours.toFixed(0) + '%</b> ours &nbsp;/&nbsp; ' + t.base.toFixed(0) + '% π<sub>0.5</sub>-LoRA</span>';
      b.addEventListener('click', function () { selectTask(i); });
      rwList.appendChild(b);
    });
    function selectTask(i) {
      var t = tasks[i];
      rwList.querySelectorAll('button').forEach(function (b, j) { b.setAttribute('aria-selected', String(i === j)); });
      document.getElementById('rw-file').textContent = 'real/' + t.file;
      loadSlot(rwVideo, 'static/videos/real/' + t.file);
    }
    selectTask(0);
  }
  } catch (e) { console.error(e); }

  try {
  // ---------- simulation comparison player (same initial state, pi0.5-LoRA left, Ours right) ----------
  var simSets = [
    { name: 'LIBERO-OOD', items: [
      { label: 'Goal-OOD', instr: 'Put the wine bottle in the bowl', file: 'ood_wine_bowl.mp4', ours: 90, base: 36 },
      { label: 'Spatial-OOD', instr: 'Put the bowl at table center on the stove', file: 'ood_bowl_center_stove.mp4', ours: 100, base: 4 }
    ] },
    { name: 'LIBERO-10', items: [
      { label: '0 demos', instr: 'Put both the alphabet soup and the cream cheese box in the basket', file: 'l10_0shot_soup_cheese.mp4', ours: 30, base: 10 },
      { label: '1 demo', instr: 'Pick up the book and place it in the back compartment of the caddy', file: 'l10_1shot_book_caddy.mp4', ours: 86, base: 62 },
      { label: '5 demos', instr: 'Put both the alphabet soup and the tomato sauce in the basket', file: 'l10_5shot_soup_tomato.mp4', ours: 42, base: 14 }
    ] }
  ];
  var simList = document.getElementById('sim-list');
  var simBench = document.getElementById('sim-bench');
  if (simList && simBench) {
    var simVideo = document.getElementById('sim-video');
    var pickSimTask = function (items, i) {
      simList.querySelectorAll('button').forEach(function (b, k) { b.setAttribute('aria-selected', String(i === k)); });
      document.getElementById('sim-file').textContent = 'sim/' + items[i].file;
      loadSlot(simVideo, 'static/videos/sim/' + items[i].file);
    };
    var pickBench = function (bi) {
      simBench.querySelectorAll('button').forEach(function (b, k) { b.setAttribute('aria-selected', String(bi === k)); });
      var items = simSets[bi].items;
      simList.innerHTML = '';
      items.forEach(function (t, i) {
        var b = document.createElement('button');
        b.type = 'button';
        b.setAttribute('role', 'tab');
        b.innerHTML =
          '<span class="k">' + t.label + '</span>' +
          '<span class="t">' + t.instr + '</span>' +
          '<span class="s"><b>' + t.ours + '%</b> ours &nbsp;/&nbsp; ' + t.base + '% π<sub>0.5</sub>-LoRA</span>';
        b.addEventListener('click', function () { pickSimTask(items, i); });
        simList.appendChild(b);
      });
      pickSimTask(items, 0);
      var sb = document.getElementById('sim-bars');
      if (sb) renderGroups(sb, simBars[bi].groups, simBars[bi].max);
    };
    simSets.forEach(function (s, bi) {
      var b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('role', 'tab');
      b.textContent = s.name;
      b.addEventListener('click', function () { pickBench(bi); });
      simBench.appendChild(b);
    });
    pickBench(0);
  }
  } catch (e) { console.error(e); }

  try {
  // ---------- UMAP toggle ----------
  var umapSeg = document.getElementById('umap-seg');
  if (umapSeg) {
    var caps = [
      'Points colored by adapter. Points cluster by adapter rather than by task.',
      'Points colored by task, with opacity proportional to their router weight. Each adapter is shared across tasks.'
    ];
    var imgs = document.querySelectorAll('.umap-row .swap img');
    var cap = document.getElementById('umap-cap');
    function selectUmap(i) {
      umapSeg.querySelectorAll('button').forEach(function (b, j) { b.setAttribute('aria-selected', String(i === j)); });
      imgs.forEach(function (im, j) { im.classList.toggle('on', i === j); });
      cap.textContent = caps[i];
    }
    umapSeg.querySelectorAll('button').forEach(function (b) {
      b.addEventListener('click', function () { selectUmap(Number(b.dataset.i)); });
    });
    selectUmap(0);
  }
  } catch (e) { console.error(e); }

  try {
  // ---------- click to enlarge ----------
  var lb = document.getElementById('lightbox');
  if (lb) {
    var lbImg = lb.querySelector('img');
    document.querySelectorAll('img.zoomable').forEach(function (im) {
      im.addEventListener('click', function () {
        lbImg.src = im.src; lbImg.alt = im.alt;
        lb.classList.add('open'); lb.setAttribute('aria-hidden', 'false');
      });
    });
    function close() { lb.classList.remove('open'); lb.setAttribute('aria-hidden', 'true'); }
    lb.addEventListener('click', close);
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') close(); });
  }
  } catch (e) { console.error(e); }

  try {
  // ---------- copy BibTeX ----------
  var copyBtn = document.getElementById('copy-bib');
  if (copyBtn) {
    copyBtn.addEventListener('click', function () {
      var txt = document.getElementById('bib').textContent;
      var done = function () { copyBtn.textContent = 'Copied'; setTimeout(function () { copyBtn.textContent = 'Copy'; }, 1500); };
      if (navigator.clipboard) navigator.clipboard.writeText(txt).then(done, function () {});
    });
  }
  } catch (e) { console.error(e); }

  // ---------- fade sections in on scroll (added last, so an earlier error never leaves the page hidden) ----------
  try {
    var els = document.querySelectorAll('.reveal');
    if ('IntersectionObserver' in window && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      document.documentElement.classList.add('js');
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } });
      }, { threshold: 0.05 });
      els.forEach(function (el) { io.observe(el); });
      setTimeout(function () { els.forEach(function (el) { el.classList.add('in'); }); }, 2500);
    }
  } catch (e) {
    document.documentElement.classList.remove('js');
  }
})();
