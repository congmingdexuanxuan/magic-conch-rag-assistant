-- Required once, before starting this backend revision, against its existing MySQL database.
-- Use your normal migration account and backup procedure. Existing rows remain NULL.
-- This file is not auto-run by Spring Boot. Do not reapply after the column exists.
ALTER TABLE chat_message ADD COLUMN sources_json JSON NULL;
