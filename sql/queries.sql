-- sql/queries.sql -- Part A analytical queries (SQLite 3.25+).
-- Each query starts with a "-- name: Qn" marker; part_a_data.py splits the file on these markers and runs them.
-- Only successful recharges are used (status = 'success').

-- name: Q1
-- Revenue by plan: INNER JOIN recharges -> subscribers -> plans.
SELECT p.plan_name,
       SUM(r.amount_inr)                 AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2)       AS avg_recharge_inr,
       COUNT(DISTINCT r.subscriber_id)   AS subscribers
FROM recharges r
INNER JOIN subscribers s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- name: Q2
-- Subscribers who never successfully recharged: LEFT JOIN keeps every subscriber, the anti-join keeps the unmatched ones.
SELECT s.subscriber_id, s.tenure_months, s.plan_id, s.city
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id
      AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- name: Q3
-- Ranking within a city: RANK, DENSE_RANK and ROW_NUMBER side by side.
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total_inr
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT city, subscriber_id, total_inr,
       RANK()       OVER (PARTITION BY city ORDER BY total_inr DESC)                 AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC)                 AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_inr DESC, subscriber_id)  AS row_num
FROM totals
ORDER BY city, row_num;

-- name: Q4
-- Running total of successful recharges for subscriber TP00010.
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
