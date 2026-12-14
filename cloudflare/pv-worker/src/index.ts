/// <reference types="@cloudflare/workers-types" />

/**
 * blog-pv —— 极简页面浏览量服务
 *
 *   POST /hit    { "path": "/2026/06/28/xxx/", "type": "post" } -> { views }
 *   GET  /views?path=/2026/06/28/xxx/           -> { views }
 *   GET  /stats                                 -> { site, today, yesterday, top[] }
 *
 * 设计取舍：
 * - 用 D1 而不是 KV：需要按天聚合与排行，KV 不适合范围查询。
 * - 每行写入 1 次 upsert，免费额度 10 万行/天，个人博客绰绰有余。
 * - 去重放在客户端（sessionStorage），服务端不存 IP，避免额外表与隐私负担。
 */

export interface Env {
  DB: D1Database;
  ALLOWED_ORIGINS?: string;
  STATS_TOKEN?: string;
}

const CACHE_TTL = 60; // GET /views 边缘缓存秒数

/** 统计用的自然日按站点时区切分，避免 UTC 让「今日」在北京时间早上 8 点才翻篇 */
const SITE_TZ = 'Asia/Shanghai';

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const origin = req.headers.get('Origin') ?? '';
    const cors = corsHeaders(origin, env);

    if (req.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: cors });
    }

    try {
      if (url.pathname === '/hit' && req.method === 'POST') {
        return await handleHit(req, env, cors);
      }
      if (url.pathname === '/views' && req.method === 'GET') {
        return await handleViews(url, env, cors);
      }
      if (url.pathname === '/stats' && req.method === 'GET') {
        return await handleStats(url, env, cors);
      }
      return json({ error: 'not_found' }, 404, cors);
    } catch (err) {
      return json({ error: 'internal_error', detail: String(err) }, 500, cors);
    }
  }
};

/* ---------------- handlers ---------------- */

async function handleHit(req: Request, env: Env, cors: HeadersInit): Promise<Response> {
  const body = (await req.json().catch(() => null)) as { path?: string; type?: string } | null;
  const path = normalizePath(body?.path);
  if (!path) return json({ error: 'invalid_path' }, 400, cors);

  /* 文章页额外记账，用于单篇阅读量与文章排行；所有页面都进 page_* */
  const isPost = body?.type === 'post';
  const now = Date.now();
  const day = siteDay(new Date(now));

  const row = await env.DB.prepare(
    `INSERT INTO page_views (path, total, updated_at) VALUES (?1, 1, ?2)
     ON CONFLICT(path) DO UPDATE SET total = total + 1, updated_at = excluded.updated_at
     RETURNING total`
  )
    .bind(path, now)
    .first<{ total: number }>();

  const writes: D1PreparedStatement[] = [
    env.DB.prepare(
      `INSERT INTO page_daily (day, path, hits) VALUES (?1, ?2, 1)
       ON CONFLICT(day, path) DO UPDATE SET hits = hits + 1`
    ).bind(day, path),
    env.DB.prepare(
      `INSERT INTO site_daily (day, hits) VALUES (?1, 1)
       ON CONFLICT(day) DO UPDATE SET hits = hits + 1`
    ).bind(day)
  ];

  if (isPost) {
    writes.push(
      env.DB.prepare(
        `INSERT INTO views (path, total, updated_at) VALUES (?1, 1, ?2)
         ON CONFLICT(path) DO UPDATE SET total = total + 1, updated_at = excluded.updated_at`
      ).bind(path, now),
      env.DB.prepare(
        `INSERT INTO daily (day, path, hits) VALUES (?1, ?2, 1)
         ON CONFLICT(day, path) DO UPDATE SET hits = hits + 1`
      ).bind(day, path)
    );
  }

  await env.DB.batch(writes);

  return json({ views: row?.total ?? 1 }, 200, cors);
}

async function handleViews(url: URL, env: Env, cors: HeadersInit): Promise<Response> {
  const path = normalizePath(url.searchParams.get('path'));
  if (!path) return json({ error: 'invalid_path' }, 400, cors);

  const cache = caches.default;
  const cacheKey = new Request(`https://cache.internal/views?path=${encodeURIComponent(path)}`, {
    method: 'GET'
  });
  const hit = await cache.match(cacheKey);
  if (hit) {
    const body = await hit.text();
    return new Response(body, {
      headers: { ...cors, 'content-type': 'application/json', 'x-cache': 'HIT' }
    });
  }

  const row = await env.DB.prepare('SELECT total FROM views WHERE path = ?1')
    .bind(path)
    .first<{ total: number }>();
  const payload = JSON.stringify({ path, views: row?.total ?? 0 });

  await cache.put(
    cacheKey,
    new Response(payload, {
      headers: {
        'content-type': 'application/json',
        'cache-control': `public, max-age=${CACHE_TTL}`
      }
    })
  );

  return new Response(payload, {
    headers: { ...cors, 'content-type': 'application/json', 'x-cache': 'MISS' }
  });
}

async function handleStats(url: URL, env: Env, cors: HeadersInit): Promise<Response> {
  if (env.STATS_TOKEN && url.searchParams.get('token') !== env.STATS_TOKEN) {
    return json({ error: 'unauthorized' }, 401, cors);
  }

  const now = new Date();
  const today = siteDay(now);
  const yesterday = siteDay(new Date(now.getTime() - 86400000));

  const [site, todayRow, yesterdayRow, top] = await Promise.all([
    env.DB.prepare('SELECT COALESCE(SUM(total), 0) AS n FROM page_views').first<{ n: number }>(),
    env.DB.prepare('SELECT COALESCE(hits, 0) AS n FROM site_daily WHERE day = ?1')
      .bind(today)
      .first<{ n: number }>(),
    env.DB.prepare('SELECT COALESCE(hits, 0) AS n FROM site_daily WHERE day = ?1')
      .bind(yesterday)
      .first<{ n: number }>(),
    env.DB.prepare(
      `SELECT path, total FROM views ORDER BY total DESC LIMIT 10`
    ).all<{ path: string; total: number }>()
  ]);

  return json(
    {
      site: site?.n ?? 0,
      today: todayRow?.n ?? 0,
      yesterday: yesterdayRow?.n ?? 0,
      top: top.results ?? []
    },
    200,
    cors
  );
}

/* ---------------- helpers ---------------- */

/** 返回站点时区下的 YYYY-MM-DD */
export function siteDay(d: Date = new Date(), tz: string = SITE_TZ): string {
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone: tz,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit'
  }).formatToParts(d);
  const pick = (type: string) => parts.find(p => p.type === type)?.value ?? '';
  return `${pick('year')}-${pick('month')}-${pick('day')}`;
}

function json(data: unknown, status: number, headers: HeadersInit): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { ...headers, 'content-type': 'application/json; charset=utf-8' }
  });
}

function corsHeaders(origin: string, env: Env): Record<string, string> {
  const allowed = (env.ALLOWED_ORIGINS ?? '')
    .split(',')
    .map(s => s.trim())
    .filter(Boolean);

  const headers: Record<string, string> = {
    'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Access-Control-Max-Age': '86400',
    Vary: 'Origin'
  };

  if (origin && (allowed.length === 0 || allowed.includes(origin))) {
    headers['Access-Control-Allow-Origin'] = origin;
  }
  return headers;
}

/** 只接受站内 HTML 页面路径，杜绝把静态资源灌进统计表 */
export function normalizePath(raw: string | null | undefined): string | null {
  if (typeof raw !== 'string') return null;
  let p = raw.trim();
  if (!p.startsWith('/')) return null;

  p = p.split('#')[0].split('?')[0];
  if (/\.(css|js|mjs|png|jpe?g|gif|svg|webp|avif|ico|json|xml|txt|map|woff2?|ttf|mp4|webm)$/i.test(p)) {
    return null;
  }
  if (p.endsWith('/index.html')) p = p.slice(0, -'index.html'.length);
  if (!p.endsWith('/')) p += '/';
  if (p.length > 200) p = p.slice(0, 200);

  return p;
}
