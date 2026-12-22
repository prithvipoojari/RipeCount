-- psql quotes the environment values as SQL literals. Neither app role owns objects.
\getenv loader_password LOADER_PASSWORD
\getenv reader_password READER_PASSWORD
CREATE ROLE rc_loader LOGIN PASSWORD :'loader_password';
CREATE ROLE rc_reader LOGIN PASSWORD :'reader_password';
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE TEMP ON DATABASE ripecount FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO rc_loader, rc_reader;
GRANT INSERT, DELETE ON images TO rc_loader;
GRANT INSERT ON detections TO rc_loader;
GRANT SELECT ON block_daily TO rc_reader;
ALTER ROLE rc_reader SET default_transaction_read_only TO on;
ALTER ROLE rc_reader SET statement_timeout TO '3s';
