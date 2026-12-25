-- Run after training:  sqlite3 data/transactions.db < sql/analysis.sql

-- 1. How rare is fraud?
SELECT COUNT(*) AS total, SUM(Class) AS frauds,
       ROUND(100.0 * AVG(Class), 3) AS fraud_pct
FROM transactions;

-- 2. Fraud rate by amount band
SELECT CASE WHEN Amount < 10 THEN '1. under 10'
            WHEN Amount < 100 THEN '2. 10-99'
            WHEN Amount < 1000 THEN '3. 100-999'
            ELSE '4. 1000+' END AS band,
       COUNT(*) AS total, SUM(Class) AS frauds,
       ROUND(100.0 * AVG(Class), 3) AS fraud_pct
FROM transactions GROUP BY band ORDER BY band;

-- 3. Fraud by hour since the first transaction
SELECT CAST(Time / 3600 AS INT) % 24 AS hour,
       COUNT(*) AS total, SUM(Class) AS frauds
FROM transactions GROUP BY hour ORDER BY hour;
