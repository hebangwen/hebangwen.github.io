-- Cloudflare D1 schema for blog page views
-- 用法：wrangler d1 execute blog-views --remote --file=./schema.sql

-- 每篇文章的累计浏览量
CREATE TABLE IF NOT EXISTS views (
  path       TEXT PRIMARY KEY,
  total      INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL
);

-- 按天聚合，用于趋势图/“今日阅读”
CREATE TABLE IF NOT EXISTS daily (
  day   TEXT NOT NULL,
  path  TEXT NOT NULL,
  hits  INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, path)
);

-- 站点级按天总量，避免每次 SUM 全表
CREATE TABLE IF NOT EXISTS site_daily (
  day  TEXT PRIMARY KEY,
  hits INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_views_total ON views (total DESC);
CREATE INDEX IF NOT EXISTS idx_daily_day ON daily (day);

-- 全站页面浏览量（含首页、归档、标签、分类等）
CREATE TABLE IF NOT EXISTS page_views (
  path       TEXT PRIMARY KEY,
  total      INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL
);

-- 全站按天聚合
CREATE TABLE IF NOT EXISTS page_daily (
  day   TEXT NOT NULL,
  path  TEXT NOT NULL,
  hits  INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, path)
);

CREATE INDEX IF NOT EXISTS idx_page_views_total ON page_views (total DESC);
CREATE INDEX IF NOT EXISTS idx_page_daily_day ON page_daily (day);
