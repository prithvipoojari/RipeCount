-- One replaceable snapshot of test predictions, grouped by simulated metadata.
CREATE TABLE images (
    filename text PRIMARY KEY,
    block_id smallint NOT NULL CHECK (block_id BETWEEN 1 AND 3),
    observed_on date NOT NULL,
    simulated boolean NOT NULL DEFAULT true CHECK (simulated)
);

CREATE TABLE detections (
    filename text REFERENCES images ON DELETE CASCADE,
    instance_id integer CHECK (instance_id > 0),
    ripeness text NOT NULL CHECK (ripeness IN ('unripe', 'half-ripe', 'ripe')),
    score double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    box_xyxy double precision[] NOT NULL CHECK (cardinality(box_xyxy) = 4),
    polygon_xy double precision[] NOT NULL CHECK (
        cardinality(polygon_xy) = 0 OR
        (cardinality(polygon_xy) >= 6 AND cardinality(polygon_xy) % 2 = 0)
    ),
    PRIMARY KEY (filename, instance_id)
);
