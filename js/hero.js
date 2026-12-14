/* =========================================================
   Homepage cover —— 因果注意力矩阵 + 滚动让位
   入口：_config.butterfly.yml -> inject.bottom
   画法：下三角，第 i 行是第 i 个 token 的注意力。
   每行固定选 K 个 key（近邻 + 少量远处，像稀疏注意力的 top-k），
   新行长出来时选中格亮强调色，随后沉回墨色；悬停某行可回看。
   关闭动画时只画一张静态的完整矩阵。
   ========================================================= */
(function () {
  'use strict';

  var header = document.getElementById('page-header');
  if (!header || !header.classList.contains('full_page')) return;

  /* 归档/标签/分类页在 Butterfly 里同样带 full_page，只有首页才有 #recent-posts */
  if (!document.getElementById('recent-posts')) return;
  document.body.classList.add('is-home');

  var cv = document.getElementById('hero-matrix');
  if (!cv || !cv.getContext) return;

  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var ctx = cv.getContext('2d');
  var W = 0, H = 0, dpr = 1, cell = 20, gap = 2, n = 0, ox = 0, oy = 0;
  var rows = [];          // rows[i] = 该行选中的 key 下标
  var born = [];          // born[i] = 该行出生时间（ms）
  var shown = 0;          // 已长出的行数
  var hover = -1;
  var STEP = 110;         // 每个 token 的间隔
  var HOLD = 2600;        // 铺满后停留
  var K = 4;
  var start = 0, lastFull = 0;
  var INK = '107,118,123', ACC = '78,168,222';

  /* 确定性伪随机，保证每次刷新长得一样 */
  function rnd(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function build() {
    var r = rnd(20240301);
    rows = [];
    for (var i = 0; i < n; i++) {
      var pick = {};
      pick[i] = 1;                                   // 总是看自己
      if (i > 0) pick[i - 1] = 1;                    // 近邻
      var guard = 0;
      while (Object.keys(pick).length < Math.min(K, i + 1) && guard++ < 30) {
        var far = r() < 0.5 ? Math.floor(r() * i) : Math.max(0, i - 2 - Math.floor(r() * 5));
        pick[far] = 1;
      }
      rows.push(pick);
    }
  }

  function resize() {
    var rect = header.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = rect.width;
    H = rect.height;
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
    cell = W < 769 ? 14 : 20;
    /* 矩阵贴右上：行数取能放下的最大值，列同宽 */
    n = Math.max(8, Math.min(Math.floor((H - 70) / cell), Math.floor((W * 0.95) / cell)));
    ox = W - n * cell - (W < 769 ? 6 : 28);
    oy = 64;
    build();
    born = [];
    if (reduce) shown = n;
    draw(performance.now());
  }

  function draw(t) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    var s = cell - gap;
    for (var i = 0; i < shown; i++) {
      var age = reduce ? 1e9 : t - (born[i] || t);
      var glow = Math.max(0, 1 - age / 1100);       // 新行的强调色衰减
      var isHover = i === hover;
      for (var j = 0; j <= i; j++) {
        var x = ox + j * cell, y = oy + i * cell;
        var hit = rows[i][j];
        if (hit) {
          var a = 0.5 + 0.5 * glow;
          ctx.fillStyle = (glow > 0 || isHover)
            ? 'rgba(' + ACC + ',' + (isHover ? 1 : a) + ')'
            : 'rgba(' + INK + ',0.62)';
        } else {
          ctx.fillStyle = 'rgba(' + INK + ',' + (isHover ? 0.2 : 0.1) + ')';
        }
        ctx.fillRect(x, y, s, s);
      }
    }
    /* 正在生成的那一行：光标 */
    if (!reduce && shown < n) {
      var cy = oy + shown * cell;
      ctx.fillStyle = 'rgba(' + ACC + ',0.9)';
      ctx.fillRect(ox + shown * cell, cy, s, s);
    }
  }

  function frame(t) {
    if (!start) start = t;
    if (shown < n) {
      var want = Math.min(n, Math.floor((t - start) / STEP));
      while (shown < want) { born[shown] = t; shown++; }
      if (shown === n) lastFull = t;
    } else if (t - lastFull > HOLD) {
      shown = 0; born = []; start = t; hover = -1;      // 下一轮解码
    }
    draw(t);
    if (!document.hidden && !pageHidden) raf = window.requestAnimationFrame(frame);
    else raf = 0;
  }

  var raf = 0, pageHidden = false;
  function run() { if (!raf && !reduce) raf = window.requestAnimationFrame(frame); }

  resize();
  if (!reduce) {
    run();
    window.addEventListener('resize', resize);
    document.addEventListener('visibilitychange', run);
    /* 刊头滚出视口就停绘 */
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) {
        pageHidden = !es[0].isIntersecting;
        if (!pageHidden) run();
      }).observe(header);
    }
    /* 悬停回看：canvas 本身不接事件，监听刊头 */
    header.addEventListener('pointermove', function (e) {
      var r = header.getBoundingClientRect();
      var i = Math.floor((e.clientY - r.top - oy) / cell);
      var j = Math.floor((e.clientX - r.left - ox) / cell);
      hover = (i >= 0 && i < shown && j >= 0 && j <= i) ? i : -1;
    }, { passive: true });
    header.addEventListener('pointerleave', function () { hover = -1; });
  } else {
    window.addEventListener('resize', resize);
  }

  /* 滚动时轻微上移并淡出 */
  var info = document.querySelector('#site-info.hero');
  if (!info || reduce) return;
  var ticking = false;
  function update() {
    ticking = false;
    var y = window.scrollY || window.pageYOffset || 0;
    var p = Math.min(1, y / (header.offsetHeight || 1));
    header.style.setProperty('--hero-shift', (-p * 40).toFixed(1) + 'px');
    header.style.setProperty('--hero-fade', (1 - p).toFixed(3));
  }
  window.addEventListener('scroll', function () {
    if (ticking) return;
    ticking = true;
    window.requestAnimationFrame(update);
  }, { passive: true });
})();
