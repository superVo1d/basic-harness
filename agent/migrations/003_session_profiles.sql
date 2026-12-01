CREATE TABLE session_profiles (
    user_id text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    id text NOT NULL,
    config jsonb NOT NULL,
    PRIMARY KEY (user_id, id)
);

ALTER TABLE sessions ADD COLUMN profile jsonb;
