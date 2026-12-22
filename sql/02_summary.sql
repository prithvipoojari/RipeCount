-- Left join keeps images without detections. COUNT(*) would count a phantom fruit.
CREATE VIEW block_daily AS
WITH totals AS (
    SELECT i.block_id, i.observed_on, i.simulated,
           count(DISTINCT i.filename) AS photos,
           count(d.ripeness) AS total,
           count(*) FILTER (WHERE d.ripeness = 'unripe') AS unripe,
           count(*) FILTER (WHERE d.ripeness = 'half-ripe') AS half_ripe,
           count(*) FILTER (WHERE d.ripeness = 'ripe') AS ripe
    FROM images AS i LEFT JOIN detections AS d USING (filename)
    GROUP BY i.block_id, i.observed_on, i.simulated
)
SELECT totals.*,
       1.0 * ripe / nullif(total, 0) AS ripe_share,
       total > 0 AND ripe * 5 >= total * 3 AS alert
FROM totals;
